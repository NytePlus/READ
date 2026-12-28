# 实验目的：用三句合成英文检查同一纠错系统是否按需使用联网工具，不读取评测数据。
# 下表为改成单句提示前的实测，脚本运行时使用当前联网提示。
# 类型       | 检索次数 | 结果条数 | 输出含预期拼写
# 日常对话   | 0        | 0        | 是
# 固有名词   | 0        | 0        | 是
# 新发布名   | 1        | 5        | 是
"""Explicit, billable smoke check. No dataset, credentials or search content are printed."""

import os
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model.backends.llm_postedit import DeepSeekPostEditor, PostEditError

CASES = (
    (
        "recent",
        "This morning's press release just named the newest DeepSeek API model Deep Seek Vee four one Flesh twelve fourteen.",
    ),
    ("known", "We saw the eye full tower while we were in Paris."),
    ("stable", "We had a lovely quiet evening at home."),
)

if __name__ == "__main__":
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    editor = DeepSeekPostEditor(web="auto")
    for label, text in CASES:
        try:
            result = editor.generate(text)
        except PostEditError as exc:
            sys.exit(str(exc))
        print(
            label,
            result["finish"],
            "searches",
            result["searches"],
            "failures",
            result["failed_searches"],
            "results",
            result["results"],
            "reasoning_tokens",
            result["reasoning_tokens"],
            "changed",
            text != result["generated"],
            "expected_form",
            {"recent": "flash", "known": "eiffel tower", "stable": text.lower()}[label]
            in result["generated"].lower(),
            flush=True,
        )
