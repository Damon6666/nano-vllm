from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        #同时有「每步最多多少条序列」和「每步 prefill 最多多少 token」两道闸， max_num_batched_tokens 是为了chunked prefill 用的
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque() # 等待队列， waiting 为空时，schedule() 才走 decode 分支
        self.running: deque[Sequence] = deque() # 正在运行队列， running 为空时，schedule() 才走 prefill 分支

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = [] #本轮排队中 给 ModelRunner.run() 去算的一批 Sequence， 
        num_batched_tokens = 0

        # prefill
        """
        - 能 prefill， 就不要decode
        - self.waiting 非空 = 调度器里 至少有一条序列还在「等做 / 继续做 Prefill」还没完成「整段 prompt 的 KV 都进 cache」这一步，因此 不会在本轮 schedule() 里走 decode（
        「waiting 有活就优先 prefill」。
        """
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
"""
num_cached_tokens + num_scheduled_tokens == num_tokens 有啥意义:
- 决定队列迁移, 齐了 → waiting 弹出，进 running 做 decode
- 没齐, 留在 waiting，下一步继续 chunked prefill
"""
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:#判断本步是否是 prompt 最后一块 prefill
                seq.status = SequenceStatus.RUNNING
                #prompt 的 KV 这轮算完就齐了 → waiting 弹出，进 running 做 decode
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
'''
只要 prefill 循环里排进了至少一条序列，就立刻返回，第二个返回值 True 表示本轮是 prefill。
同一轮 schedule() 不会再走下面的 decode 分支——prefill 优先。
'''
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1 # 本轮只算 1 个 token（decode 一步）
                seq.is_prefill = False # 标记为 decode
                self.block_manager.may_append(seq) # 如果需要，为 decode 分配新的物理块
                scheduled_seqs.append(seq) # 把 seq 放进本轮 forward 的 batch 
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens #把本轮 forward 刚算完 KV 的 token 数，累加进「已缓存 KV 的总数」
            seq.num_scheduled_tokens = 0 #本轮 forward 已经结束，重置本轮算的 token 数为 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue # 如果本轮是 prefill，并且「已缓存 KV 的总数」还没达到 prompt 总 token 数，说明 prefill 还没结束，跳过本次 append_token()
            seq.append_token(token_id) # 否则，把本轮 forward 刚算完的 token 追加进序列
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens: # 如果本轮 forward 刚算完的 token 是 EOS，或者序列的 completion token 数达到了 max_tokens，则标记为 FINISHED
                seq.status = SequenceStatus.FINISHED # 标记为 FINISHED
                self.block_manager.deallocate(seq) # 释放本轮 forward 占用的 KV cache 内存
                self.running.remove(seq) # 把 seq 从 running 队列中移除
