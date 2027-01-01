# 复现指南

[研究报告](README.md) · [逐模型指标](metrics.csv) · [完整结果](results.json) · [实验规则](protocol.md)

## 运行条件

工作树为 READ/.worktrees/reflect-mi，分支为 experiment/reflect-mi。以下命令在工作树根目录执行。使用项目已有 Python 3.12 环境，NumPy 2.4.6、SciPy 1.18.0、scikit-learn 1.9.0、PyTorch 2.7.1。使用 CPU，每进程一个计算线程。代码不请求 GPU，不重新解码音频。

上游候选、转写与 RNN-T 分数来自[五语料实验](../nemo-aishell.md)，需要在本地已有数据访问权限。这些缓存和逐条预测未上传。新读者可直接阅读汇总、检查 710 行模型结果，并使用以下合成检查，不需要音频或转写。

~~bash
export PYTHONPATH=.:.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m exp.tmp.audit_nemo_course_check --synthetic-only
~~

## 从已打分候选复现

`exp/results/nemo-aishell` 和 `exp/results/nemo-aishell2` 是五语料实验的两个输出目录。该实验的标签 AISHELL 由目录区分。本次输出统一在 `exp/results/nemo-course`。变更输入或算法时请在新工作树内重跑，避免复用历史输出。run 任务按完整任务名续跑，添加 --redo 可重训。stability、ablate、learning 也会跳过已有单语料结果。

~~bash
root=$(cd ../.. && pwd)
py=$root/.whisper312/bin/python
unset AIS_OUT
export PYTHONPATH=.:.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$py" -m exp.tmp.audit_nemo_course_data "$root"
"$py" -m exp.tmp.audit_nemo_course_run classic
"$py" -m exp.tmp.audit_nemo_course_run neural --seed 42 73 181
"$py" -m exp.tmp.audit_nemo_course_run diffusion --seed 42 73 181
for step in context confidence geometry stability robust ablate learning refine; do
  "$py" -m "exp.tmp.audit_nemo_course_${step}"
done
"$py" -m exp.tmp.audit_nemo_course_check --replay
"$py" -m exp.tmp.audit_nemo_course_summary
"$py" -m exp.tmp.audit_nemo_course_report
~~

最后一步生成 README、离线 HTML 和矢量图。打印 HTML 时选 A4、缩放 100%、背景图形开启、关闭浏览器默认页眉页脚。PDF 阅读版由同一 HTML 打印。报告不包含原始音频、逐条转写或识别模型权重。

## 字段和模型

每个语料和标签口径有 18 个仅分数传统配置、7 个额外文本版本、4 个加性样条与核岭配置、14 个神经配置，共 43 个。两种口径、五个语料和神经配置的额外两次初始化合计 710 行。附加的首选二元回归、输入消融与投影检查不在该计数内。

- unique 保留唯一最优，all 对多个最优名次分摊单位质量。结果 JSON 中 confidence.hit 以并列即命中为标签。三者均排除单候选句。
- corpus 中 AISHELL、AISHELL2、Ali 分别指 AISHELL-1、AISHELL-2 iOS、AliMeeting。
- raw 为原分数 softmax，temp 为 Brier 温度，kprior 为各候选数的开发集名次频率。basis 为折线基，spline 为平滑样条，additive 为加性 B 样条，kernel 为近似高斯核岭回归，kde 使用前两名分差的核加权频率。
- 后缀 _text 增加文本统计。cnn0 关闭 Dropout，causal 屏蔽后续名次，不生成转写。SVM 使用一对其余的平方合页损失分类器，parameter 为 C / 间隔乘数。PCA 回归的 parameter 为保留维度 / Ridge 系数。其余 parameter 可能是正则强度、带宽或更新次数，内部另行选型的单版本方法填 0，细节在 details。
- 选择先比较 dev_oof_brier，无种子投票。methods.*.curve 是开发折外损失随更新步数变化的字典，learning 是另行记录的首折轨迹。results.json 中 ci 数组依次为 0.5%、2.5%、97.5%、99.5% 分位点。模型比较的 delta 为前者减后者。
- top_ece 按十个等宽箱，top_brier 为候选分布第一项的平方误差。flat_share 表示首项与 1/K 的差小于 1e-7。向量概率可以为零。表格打印存在舍入，分差很小时请查看 JSON 原值。

## 附加校正

refine 使用外层五折与内部最多五折的分组交叉验证。AISHELL-2 外层训练只有四个组，内层改用四折。训练折内部重新选基础标量回归器，用折外输出拟合映射。对比原样保留、非负斜率仿射、保序回归和高斯核局部均值。局部均值带宽为 0.015、0.05、0.1，按 0.001 离散化输入。外层按二元 Brier 选映射。最终用于算图的分箱由校正前的输出固定。refine.all 的目标为“并列即命中”，对应 confidence.hit，区别于 confidence.all 的分摊定义。

置信度曲线区间固定模型，二阶段相对第一阶段的差值使用 3,000 次配对重采样。输入消融为 2,000 次，开发组重训为 200 次。其他主要测试比较为 5,000 次。ASRU 的测试缺少真实分组，逐句重采样可能低估相关性。

配套脚本均在 `exp/tmp/audit_nemo_course_*.py`。数据索引摘要保存在 results.json 的 data 中。生成报告还需 geometry 步骤产生的本地二维坐标，公开图形仅含聚合诊断与无标识的嵌入点。前沿方法在此均为课程级小模型实验，未改动生产推理代码。
