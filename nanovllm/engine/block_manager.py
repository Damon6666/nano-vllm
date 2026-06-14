from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
'''
KV cache 的容量在启动时就定死了；运行时只是在固定的 num_kvcache_blocks 个槽位之间分配和回收，不会动态申请新的 KV cache 内存。
所以， 所有的内存都是先申请好的， 不是在 self.free_block_ids 里， 就是 在 self.used_block_ids
'''
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        #prefix != -1：不是第一块，先把前一块的 hash（8 字节 little-endian）写进哈希器，再 hash 当前 token，保证 hash 带上完整前缀信息
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        # prefix == -1：第一块，没有前驱，只 hash 当前 token_ids
        h.update(np.array(token_ids).tobytes()) 
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0 # 确认这块 KV 的引用计数为 0（没有序列共用它）
        # -1 表示这块还没有有效的 prefix hash，所以没在 hash_to_block_id 里注册过
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash] # 如果这块有 hash，并且 hash_to_block_id 里注册过，就删掉
        block.reset() # 重置这块 KV 的引用计数和 token_ids
        self.used_block_ids.add(block_id) # 把这块 KV 标记为已使用
        return block_id # 返回这块 KV 的 id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids: #主要是 防hash 碰撞（collision），这是在处理 hash 命中了，但内容其实对不上 
                break
            num_cached_blocks += 1 #前缀块通过哈希 命中 了
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks: # 如果 空闲块 小于 新块数，则不能分配
            return -1
        return num_cached_blocks 

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table # 确认「首次 KV cache 块分配」，不是增量更新
        h = -1
        #allocate(seq, num_cached_blocks) 里的 num_cached_blocks 来自前面的 can_allocate()：它用 hash 扫一遍序列的前缀块，看有多少块已经在全局 KV cache 里算过、可以复用。
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h] # 1. 在 hash_to_block_id 里找到对应的物理块
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1 # 2.把引用计数 ref_count 加 1（多一条序列共用这块 KV）
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id) # 3. 把这个 block_id append 进 seq.block_table
        #为剩余逻辑块新建物理块
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # 只有当 len(seq) % self.block_size == 1 时才需要分配新的物理块， 这时看下 空闲块 够不够； 如果 len(seq) % self.block_size ！= 1， 返回true
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        '''
        把刚算完的块写入 hash 表，供以后的请求复用
        只有「整块 KV 已经算完」才值得写入 hash 表；未满的尾块不能 hash，否则内容不完整。
        '''
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return # 如果 start == end， 说明没有新的块需要写入 hash 表，直接返回
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1 # 获取前一块的 hash
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) #链式 hash（chained hash）：当前块的 hash 依赖前一块的 hash，而不是只看当前块 token。
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
