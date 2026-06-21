# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import pytest
from transformers import AutoTokenizer

from llamafactory.data.converter import SharegptDatasetConverter
from llamafactory.data.parser import DatasetAttr
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments


TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")


def _build(tools=None):
    tokenizer = AutoTokenizer.from_pretrained(TINY_LLAMA3)
    data_args = DataArguments(template="llama3", cutoff_len=8192)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    attr = DatasetAttr(load_from="file", dataset_name="t", formatting="sharegpt")
    attr.messages = "conversations"
    attr.tools = tools
    converter = SharegptDatasetConverter(dataset_attr=attr, data_args=data_args)
    processor = SupervisedDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=data_args
    )
    return tokenizer, converter, processor


def _run(converter, processor, example):
    out = converter(example)
    batch = {k: [v] for k, v in out.items()}
    enc = processor.preprocess_dataset(batch)
    return out, enc["input_ids"][0], enc["labels"][0]


def _trained_text(tokenizer, input_ids, labels):
    ids = [i for i, l in zip(input_ids, labels) if l != IGNORE_INDEX]
    return tokenizer.decode(ids, skip_special_tokens=False)


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_loss_mask_folded_history():
    r"""A per-turn `loss=False` flag keeps the turn as context but excludes it from the loss."""
    tokenizer, converter, processor = _build()
    example = {
        "conversations": [
            {"from": "human", "value": "Improve the model."},
            {"from": "gpt", "value": "Round 1 answer A.", "loss": False},
            {"from": "observation", "value": "result 1"},
            {"from": "gpt", "value": "Round 2 answer B.", "loss": True},
        ]
    }
    out, input_ids, labels = _run(converter, processor, example)
    assert out["_loss_mask"] == [False, True]
    trained = _trained_text(tokenizer, input_ids, labels)
    assert "Round 2 answer B." in trained
    assert "Round 1 answer A." not in trained


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_loss_mask_absent_is_backward_compatible():
    r"""With no `loss` flags, every assistant turn is trained (unchanged behaviour)."""
    tokenizer, converter, processor = _build()
    example = {
        "conversations": [
            {"from": "human", "value": "Improve the model."},
            {"from": "gpt", "value": "Round 1 answer A."},
            {"from": "observation", "value": "result 1"},
            {"from": "gpt", "value": "Round 2 answer B."},
        ]
    }
    out, input_ids, labels = _run(converter, processor, example)
    assert out["_loss_mask"] == [True, True]
    trained = _trained_text(tokenizer, input_ids, labels)
    assert "Round 1 answer A." in trained and "Round 2 answer B." in trained


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_loss_mask_multi_action_current_round():
    r"""All of the current round's actions are trained while the folded round is masked."""
    tokenizer, converter, processor = _build(tools=None)
    example = {
        "conversations": [
            {"from": "human", "value": "Task."},
            {"from": "function_call", "value": '[{"name": "edit", "arguments": {"x": 1}}]', "loss": False},
            {"from": "observation", "value": "ok"},
            {"from": "function_call", "value": '[{"name": "run", "arguments": {}}]', "loss": False},
            {"from": "human", "value": "metrics 0.5"},
            {"from": "function_call", "value": '[{"name": "edit", "arguments": {"x": 2}}]', "loss": True},
            {"from": "observation", "value": "ok"},
            {"from": "function_call", "value": '[{"name": "run", "arguments": {}}]', "loss": True},
        ]
    }
    out, input_ids, labels = _run(converter, processor, example)
    assert out["_loss_mask"] == [False, False, True, True]
    trained = _trained_text(tokenizer, input_ids, labels)
    # both current-round actions are trained
    assert '"x": 2' in trained
    n_trained_segments = trained.count('"name"')
    assert n_trained_segments == 2, f"expected 2 trained tool calls, got {n_trained_segments}"
