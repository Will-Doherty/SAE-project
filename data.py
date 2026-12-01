from collections import deque
from copy import deepcopy
import math
import threading
import time

import torch
from torch.utils.data import IterableDataset
import tiktoken
import datasets


class TokenizedStream(IterableDataset):
    @staticmethod
    def check_buffer_loading_latency(
        wait_durations,
        last_warning_at,
        *,
        now=None,
        wait_threshold=0.1,
        minimum_samples=20,
        slow_wait_fraction=0.5,
        warning_interval=60.0,
    ):
        # Warn when the consumer repeatedly waits for the token buffer
        if len(wait_durations) < minimum_samples:
            return last_warning_at

        recent_waits = list(wait_durations)[-minimum_samples:]
        slow_waits = sum(wait >= wait_threshold for wait in recent_waits)
        required_slow_waits = math.ceil(minimum_samples * slow_wait_fraction)
        if slow_waits < required_slow_waits:
            return last_warning_at

        now = time.monotonic() if now is None else now
        if (
            last_warning_at is not None
            and now - last_warning_at < warning_interval
        ):
            return last_warning_at

        average_wait = sum(recent_waits) / len(recent_waits)
        print(
            "WARNING: token buffer is not keeping up: "
            f"the training loop waited at least {wait_threshold:.3f}s for "
            f"{slow_waits}/{minimum_samples} recent batches "
            f"(average wait {average_wait:.3f}s)."
        )
        return now

    def __init__(
        self,
        context_len=64,
        batch_size=1,
        buffer_size_multiplier=8,
        rank=0,
        world_size=1,
    ):
        self.hf_stream = datasets.load_dataset(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            split="train",
            streaming=True,
        )
        if world_size > 1:
            self.hf_stream = self.hf_stream.shard(world_size, rank, contiguous=False)
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.context_len = context_len
        self.batch_size = batch_size
        self.buffer_size_multiplier = buffer_size_multiplier
        self.target_buffer_size = (
            self.batch_size * self.context_len * self.buffer_size_multiplier
        )
        self.text_key = "text"
        self._eot = self.tokenizer.eot_token
        self._condition = threading.Condition()
        self._token_buffer = deque()
        self._hf_state = self.hf_stream.state_dict()
        self._stream_finished = False
        self._producer_error = None
        self._started = False

    def state_dict(self):
        with self._condition:
            return {
                "context_len": self.context_len,
                "batch_size": self.batch_size,
                "hf_state": deepcopy(self._hf_state),
                "token_buffer": list(self._token_buffer),
                "stream_finished": self._stream_finished and self._producer_error is None,
            }

    def load_state_dict(self, state):
        self._hf_state = deepcopy(state["hf_state"])
        tokens = state["token_buffer"]
        self._token_buffer = deque(tokens.tolist() if torch.is_tensor(tokens) else tokens)
        self._stream_finished = state["stream_finished"]
        self.hf_stream.load_state_dict(self._hf_state)

    def _tokenize_row(self, row):
        text = row.get(self.text_key)
        tokens = self.tokenizer.encode_ordinary(text)
        tokens.append(self._eot)
        return tokens

    def __iter__(self):
        self._started = True
        row_iter = iter(self.hf_stream)
        token_buffer = self._token_buffer
        condition = self._condition
        tokens_per_batch = self.batch_size * self.context_len
        stop = threading.Event()
        wait_durations = deque(maxlen=20)
        last_buffer_warning_at = None

        def producer():
            try:
                while not self._stream_finished:
                    with condition:
                        while len(token_buffer) >= self.target_buffer_size and not stop.is_set():
                            condition.wait()
                        if stop.is_set():
                            return

                    row = next(row_iter)
                    tokens = self._tokenize_row(row)
                    hf_state = self.hf_stream.state_dict()

                    with condition:
                        if stop.is_set():
                            return
                        token_buffer.extend(tokens)
                        self._hf_state = hf_state
                        condition.notify_all()
            except StopIteration:
                pass
            except Exception as exc:
                with condition:
                    self._producer_error = exc
            finally:
                try:
                    # Release the parquet reader on its owning thread while
                    # Python is still running, before Arrow's shutdown handlers.
                    row_iter.close()
                finally:
                    with condition:
                        self._stream_finished = self._stream_finished or not stop.is_set()
                        condition.notify_all()

        worker = threading.Thread(target=producer, daemon=True, name="fineweb-token-producer")
        worker.start()

        try:
            while True:
                with condition:
                    wait_started_at = None
                    while len(token_buffer) < tokens_per_batch and not self._stream_finished:
                        if wait_started_at is None:
                            wait_started_at = time.monotonic()
                        condition.wait()

                    waited_for_buffer = (
                        time.monotonic() - wait_started_at
                        if wait_started_at is not None
                        else 0.0
                    )

                    if len(token_buffer) < tokens_per_batch and self._stream_finished:
                        return

                    batch = [token_buffer.popleft() for _ in range(tokens_per_batch)]
                    condition.notify_all()

                wait_durations.append(waited_for_buffer)
                last_buffer_warning_at = self.check_buffer_loading_latency(
                    wait_durations,
                    last_buffer_warning_at,
                )
                yield torch.tensor(batch, dtype=torch.long)
        finally:
            stop.set()
            with condition:
                condition.notify_all()
            worker.join()
