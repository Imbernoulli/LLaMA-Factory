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


QWEN3 = os.getenv("QWEN3", "Qwen/Qwen3-0.6B")


def _build():
    tokenizer = AutoTokenizer.from_pretrained(QWEN3)
    data_args = DataArguments(template="qwen3", cutoff_len=8192)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    attr = DatasetAttr(load_from="file", dataset_name="t", formatting="sharegpt")
    attr.messages = "conversations"
    attr.tools = None
    converter = SharegptDatasetConverter(dataset_attr=attr, data_args=data_args)
    processor = SupervisedDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=data_args
    )
    return tokenizer, converter, processor


def _trained(tokenizer, converter, processor, example):
    out = converter(example)
    enc = processor.preprocess_dataset({k: [v] for k, v in out.items()})
    ids, labels = enc["input_ids"][0], enc["labels"][0]
    return out, tokenizer.decode([i for i, l in zip(ids, labels) if l != IGNORE_INDEX], skip_special_tokens=False)


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_enable_thinking_false_keeps_empty_think_out_of_loss():
    r"""A no-reasoning example with enable_thinking=False trains the answer but NOT an empty <think>."""
    tokenizer, converter, processor = _build()
    example = {
        "enable_thinking": False,
        "conversations": [
            {"from": "human", "value": "List the files."},
            {"from": "gpt", "value": "Here are the files: a.py, b.py."},
        ],
    }
    out, trained = _trained(tokenizer, converter, processor, example)
    assert out["_enable_thinking"] == 0
    assert "<think>" not in trained
    assert "Here are the files" in trained


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_default_reasoning_template_trains_empty_think():
    r"""Without the override the reasoning template adds an empty <think> to the loss (the failure mode)."""
    tokenizer, converter, processor = _build()
    example = {
        "conversations": [
            {"from": "human", "value": "List the files."},
            {"from": "gpt", "value": "Here are the files: a.py, b.py."},
        ],
    }
    out, trained = _trained(tokenizer, converter, processor, example)
    assert out["_enable_thinking"] == -1
    assert "<think>" in trained


@pytest.mark.runs_on(["cpu", "mps", "cuda"])
def test_reasoning_example_unaffected():
    r"""A real-reasoning example still trains its <think> (no override)."""
    tokenizer, converter, processor = _build()
    example = {
        "conversations": [
            {"from": "human", "value": "2+2?"},
            {"from": "gpt", "value": "<think>\nadd two and two\n</think>\n\n4"},
        ],
    }
    _, trained = _trained(tokenizer, converter, processor, example)
    assert "<think>" in trained and "add two and two" in trained
