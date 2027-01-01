# Write the Chinese, chapter-by-chapter research report from evaluated metrics and score diagnostics.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Temperature | Score-only selection | Open selection
# AISHELL2 | 0.49997 | 0.48265 | 0.48739
# Ali | 0.64909 | 0.61186 | 0.58721
# ASRU | 0.67372 | 0.67372 | 0.66969
# TALCS | 0.71834 | 0.71763 | 0.69092
# AISHELL | 0.07006 | 0.06846 | 0.06626
import numpy as np
from exp.tmp.audit_nemo_course_data import load, OUT, NAMES
from exp.tmp.audit_nemo_course_render import (
    Document,
    reliability,
    compare,
    curve,
    scatter,
    PAPER,
    BASE,
)

r = load(PAPER / "results.json")
prev = load("docs/nemo-aishell.json")
labels = ["AISHELL-2", "AliMeeting", "ASRU", "TALCS", "AISHELL-1"]
names = dict(zip(NAMES, labels, strict=True))
two = "AISHELL2"
doc = Document()
page, h, p, note, small, table, math, fig = (
    doc.page,
    doc.h,
    doc.p,
    doc.note,
    doc.small,
    doc.table,
    doc.math,
    doc.fig,
)
terms = {
    "raw": "原始",
    "temp": "温度",
    "uniform": "均匀",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "lda": "LDA",
    "rrlda": "低秩 LDA",
    "spline": "平滑样条",
    "additive": "加性样条",
    "basis": "折线基",
    "local1": "局部线性",
    "local2": "局部二次",
    "kernel": "核岭",
    "kde": "核密度",
    "gmm_bic": "BIC 混合",
    "gmm_aic": "AIC 混合",
    "svm": "SVM",
    "pca": "主成分回归",
    "kprior": "按 K 分组",
    "mlp": "MLP",
    "cnn": "CNN",
    "cnn0": "无丢弃 CNN",
    "vae": "VAE",
    "transformer": "双向注意力",
    "causal": "因果注意力",
    "diffusion": "条件扩散",
}


def lab(key):
    return terms.get(key.removesuffix("_text"), key) + (
        "＋" if key.endswith("_text") else ""
    )


def num(x):
    return f"{x:.5f}"


def pc(x):
    return f"{x:.2%}"


def ci(v):
    return f"[{v[1]:+.5f}, {v[2]:+.5f}]"


def raw(n, mode="unique"):
    return r[mode][n]


def z(n, m="selected", mode="unique"):
    a = raw(n, mode)
    return a["methods"][m if m in a["methods"] else a[m]]


def b(n, m="selected", mode="unique"):
    return z(n, m, mode)["bs"]


def conf(n, m="selected", mode="unique"):
    d = r["confidence"][mode][n]
    return d["models"][m if m in d["models"] else d[m]]


def base(n, mode="unique"):
    return r["data"][n][mode]["overall"]


def matrix(methods, titles=None, nd=5):
    table(
        ["语料"] + (titles or [lab(m) for m in methods]),
        [[names[n]] + [format(b(n, m), f".{nd}f") for m in methods] for n in NAMES],
    )


def lead(s):
    p(s, True)


page("研究报告　/　五个语料 · 九章方法", "中文 NeMo 的概率能校准到什么程度？")
lead(
    "保留原始识别顺序，分别评估整组候选的概率和第一名的可信度。两者在会议与中英混合语料上会给出不同的优化方向。"
)
note(
    "**核心发现**　在 ASRU 最优候选唯一的多候选子集，原始第一名的命中率仅为 3.62%。只要概率保持原顺序并且总和为 1，第一名的平均概率就至少有 32.63%。单独估计首选事件可以避开这一限制。"
)
h("主结果　·　整组候选的 Brier 分数，越低越好")
table(
    ["语料", "样本数", "温度", "仅分数选型", "扩展选型", "扩展方案"],
    [
        [
            names[n],
            f"{base(n)['n']:,}",
            num(b(n, "temp")),
            num(b(n, "score")),
            num(b(n)),
            lab(raw(n)["selected"]),
        ]
        for n in NAMES
    ],
)
small(
    "全部按开发集五折结果选型。扩展池包含仅分数方案，＋ 表示加入候选长度、英文字母比例和空串信息。各列独立选型，同一语料按行比较。"
)
h("首选置信度　·　多候选全量，含并列命中")
p(
    "用开发集命中率作为常数基线，单独估计原始第一名属于最优集合的概率。按开发集选定第二阶段校正后，AliMeeting 的二元 Brier 从常数基线 0.1285 降至 0.0975，ASRU 从 0.0917 降至 0.0776，TALCS 从 0.0384 降至 0.0318。"
)
h("如何使用这份结果")
p(
    "**需要完整候选分布时**，在目标域开发集拟合保序模型。AliMeeting 的核岭回归从温度基线 0.64909 改善到 0.58721，但首选置信度误差上升。不要用整组分数改善代替首选可靠性验证。"
)
p(
    "**只关心原第一名是否最优时**，单独预测这一事件。五个语料的二元 Brier 都低于各自开发集命中率基线。它不进入候选归一化，也不触发回退。"
)
p(
    "**研究范围**　模型、音频和候选沿用既有实验。没有改变解码、使用投票或运行新的 REFLECT 重排，不能据此推断 CER 或 MER 下降。AISHELL-1 有训练数据同源风险。"
)
small(
    "阅读路径　02–03 数据与理论界限　·　04–13 课程九章　·　14–18 置信度、稳健性与迁移　·　19 复现与出处"
)

page("实验口径　/　DATA", "同一模型，同一候选池，两种预测任务")
lead(
    "每条语音由中文 NeMo、Whisper large-v3、Whisper medium 和 Omni-7B 各给一条转写。规范化、去重后保留 2–4 个不同候选，由同一个中文 NeMo 逐条计算 RNN-T 序列对数概率。"
)
table(
    ["语料", "测试全量", "CER", "开发唯一", "测试唯一", "多候选全量", "测试组"],
    [
        [
            names[n],
            f"{prev[n]['test']['full']['n']:,}",
            pc(prev[n]["test"]["full"]["cer"]),
            f"{r['data'][n]['dev']['unique']:,}",
            f"{base(n)['n']:,}",
            f"{base(n, 'all')['n']:,}",
            f"{r['data'][n]['test']['groups']:,}",
        ]
        for n in NAMES
    ],
)
small(
    "原始 CER 在完整测试集累计，英文按字符计算。最优候选按混合编辑错误数判定，汉字按字、英文按词。右列是全体多候选测试的重采样单位数，ASRU 按句。"
)
h("基线　原始分数与单温度校准")
p(
    "记分数为 sᵢ，令 pᵢ 与 exp(sᵢ / T) 成正比，按句归一化。T=1 为原始分布。开发集在 0.1 至 100,000 的 61 个等对数点和无穷大中选取 Brier 最小者。无穷大表示各候选均分。"
)
h("任务 A　估计每个名次成为最优候选的概率")
p(
    "按分数降序排列，固定原始顺序破同分。主分析要求最优候选唯一，标签为独热向量 y。多候选全量分析保留并列最优，按最优候选数等分标签并单独重训。单候选句没有分配问题，仅计入原始 CER。"
)
math(
    "BS = (1 / N) ∑<sub>n</sub> ∑<sub>i</sub> (p<sub>ni</sub> − y<sub>ni</sub>)²　　p₁ ≥ … ≥ p<sub>K</sub> ≥ 0　　∑ p<sub>i</sub> = 1"
)
h("任务 B　估计原始第一名成为最优候选的概率")
p(
    "用一个标量 q 估计首选事件，损失为 (q − y₁)² 的句均值。另对“并列也算命中”训练独立预测器。标量与向量的平方误差数值不能直接比较。两个任务均不使用参考答案或其他系统概率作为输入。"
)
note(
    "**独立性限制**　AISHELL-1 测试 7,176 条中有 6,926 条在 AISHELL-2 训练发布包里编号对应且转写一致。无法确认模型实际训练清单。以 AISHELL-2 iOS 为域内对照，原始 CER 5.38%，官方报告 5.3%。",
    True,
)
small(
    "上述识别结果、重叠核查及候选生成来自前次实验。AISHELL 重新批量解码，其他语料复用缓存，部分参数有差异。跨域差距不能单独归因于语言。"
)

page("理论界限　/　ORDER CONSTRAINT", "为什么第一名的概率降不下来？")
lead(
    "只要第一名的概率最大，K 个候选的总概率又等于 1，就有 p₁ ≥ 1/K。逐句取平均后，用全部分箱的误差抵消前后作比较，可得到首选 ECE 的下界。"
)
math("ECE ≥ | mean(p₁) − mean(y₁) | ≥ max(0, mean(1/K) − mean(y₁))")
fig(
    compare(
        labels,
        [[base(n)["win"] for n in NAMES], [base(n)["u"] for n in NAMES]],
        ["首选实际命中率", "平均概率下限"],
        1.0,
    ),
    "主样本的首选命中率与保序下限。下限使用各句候选数的倒数再取平均。",
)
h("知道真实答案时，整组概率能有多好？")
p(
    "若唯一最优者排第 j 名，前 j 名均须至少取得 p(j)，所以 p(j) ≤ 1/j。给定 p(j)，前 j−1 项的平方和至少为 (j−1)p(j)²。将其与 (1−p(j))² 相加，在 p(j)=1/j 取到最小值。前 j 名均分、其余取零即可达到。"
)
math("BS<sub>min</sub>(j) = 1 − 1/j　　例　j = 3　→　(1/3, 1/3, 1/3, 0)　→　2/3")
small(
    "该式假定分数严格有序。原始分数精确同分时须块内均分，并列标签也用凸投影数值求下限。下限使用测试标签，不能当作模型成绩。"
)
table(
    ["语料", "首选 ECE 下界", "均匀 BS", "先知最小 BS", "扩展方案 BS"],
    [
        [
            names[n],
            pc(base(n)["floor"]),
            num(base(n)["bs_u"]),
            num(base(n)["bs_floor"]),
            num(b(n)),
        ]
        for n in NAMES
    ],
)

page("第 01 章　/　PPT 3–27", "线性方法如何把分差变成概率？")
lead(
    "用每句的名次标签作为回归目标。在平方损失下，二元标签的条件均值就是事件发生概率。线性近似给出容易解释的起点，还能单独比较收缩和稀疏化的作用。"
)
h("特征与约束")
p(
    "令 s₁ 为最高对数分数，取 log(1+s₁−sᵢ) 和相邻名次的对数分差，补零至四名，加入候选数指示变量。扩展模型还使用各候选去空格后的对数长度、英文字母占比、与平均值的差和空串数。训练折内标准化，推理不使用模型来源 ID。"
)
math("min<sub>W,b</sub>  N⁻¹ ‖Y − XW − b‖²<sub>F</sub> + λ Ω(W)")
p(
    "普通最小二乘令 λ=0。Ridge 使用系数平方和，Lasso 逐输出使用绝对值和。预测后先对同分块取平均，再做单调回归和概率单纯形投影。逐句检验非负、归一、同分和保序条件。"
)
h("从回归到判别　·　仅使用分数的测试 Brier")
matrix(["ols", "ridge", "lasso", "lda", "rrlda"])
p(
    "LDA 假设各最优名次类别共享类内协方差，使用收缩估计并白化。解类间散布的特征分解后保留最多三个判别方向，低秩 LDA 仅保留一个。两者都用类先验与高斯判别分数计算后验，再投影。"
)
note(
    "AliMeeting 上 OLS、Ridge 和 Lasso 非常接近。AISHELL-2 上单判别方向不及完整 LDA。收缩强度和降维维数都需要针对具体语料验证。"
)
small(
    "表中 Ridge 直接对名次向量回归。上一轮候选级基函数 Ridge 单独保留为复现基线，两者设计矩阵不同。"
)

page("第 02 章　/　PPT 28–39", "线性缩放之外，概率曲线有多弯？")
lead(
    "温度只能整体调整尖锐度。样条可以让小分差和大分差对应不同的局部变化率。我们用三种复杂度不同的基函数检验这一点。"
)
h("折线基、平滑样条与加性样条")
p(
    "**折线基**　复现原有的候选级 Ridge。对数分差在 1 至 6 设置六个节点，加入排名、最高分指示及交互项，按候选数展开。折内用投影后的 Brier 选惩罚系数。"
)
math("f(x) = b + βx + ∑<sub>j</sub> γ<sub>j</sub> max(0, x − ξ<sub>j</sub>)")
p(
    "**平滑样条**　按候选数分组，横轴是前两名的对数分差。将邻近横坐标按 0.02 合并，按频数加权拟合自然三次平滑样条。λ 惩罚曲线弯曲程度，测试时超出训练区间的横坐标取边界值。"
)
math(
    "min<sub>f</sub>　∑<sub>i</sub> w<sub>i</sub> ‖y<sub>i</sub> − f(x<sub>i</sub>)‖² + λ ∫ ‖f″(u)‖² du"
)
p(
    "**加性样条**　连续特征各用五个等距节点的三次 B 样条，低基数特征保留原值。对基函数系数施加 Ridge 惩罚。该模型可以估计多个分差的非线性作用。"
)
matrix(["temp", "basis", "spline", "additive", "additive_text"])
note(
    "AISHELL-2 仅用折线基即达到 0.48265。ASRU 和 TALCS 的一维平滑样条仍接近均匀分布。改善更多来自输入提供的新信息。"
)
small("平滑样条的曲率惩罚与加性样条的系数惩罚不同，两种 λ 的数值不能横向比较。")

page("第 03 章　/　PPT 40–48", "局部邻域与核回归是否提供额外信息？")
lead(
    "在很小的分差区间里，正确率可能近似常数、直线或二次曲线。先用同一横轴比较三个局部估计，再增加输入维度。"
)
math(
    "min<sub>β</sub> ∑<sub>i</sub> K<sub>h</sub>(x<sub>i</sub> − x₀) ‖y<sub>i</sub> − ∑<sub>j=0</sub><sup>d</sup> β<sub>j</sub>(x<sub>i</sub> − x₀)<sup>j</sup>‖²"
)
p(
    "在每个候选数内，按前两名对数分差的高斯核加权。类条件核密度乘以经验先验再归一化，等价于 d=0 的局部常数预测。局部线性取 d=1，局部多项式取 d=2，两者都用截距作为预测。带宽从 0.1、0.25、0.6、1.2、3 中交叉验证选择。"
)
matrix(["kde", "local1", "local2", "kernel", "kernel_text"])
h("多特征核岭回归")
p(
    "在标准化特征上计算高斯核。核尺度由训练折最多 500 条样本的成对平方距离中位数确定。用 Nyström 方法选取至多 128 个训练基点，将核近似为显式特征，再对名次标签做多输出 Ridge。"
)
math("K(x, x′) = exp(−γ ‖x − x′‖²)　　W = (ΦᵀΦ + NλI)⁻¹ ΦᵀY")
small(
    "闭式解采用中心化后的特征和标签。固定随机种子，候选概率与首选标量分别在开发集选择 λ。"
)
note(
    "AliMeeting 的局部二次回归为 0.63415，扩展核岭为 0.58721。两者同时改变了输入和函数族。第 16 页用同一种核回归逐项拆开输入，区分两类收益。"
)
p("本章的另一条路线是用 EM 拟合分差密度。第 8 章将它与变分潜变量模型一起比较。")

page("第 04 章　/　PPT 49–62　·　模型选择", "如何避免在测试集上挑参数？")
lead(
    "每个语料使用自己的开发集。对每个模型给定的超参数，逐折拟合预处理与参数，拼接五折预测后按句平均。最终选择只看开发折外 Brier。"
)
math(
    "R̂<sub>CV</sub>(θ) = N⁻¹ ∑<sub>j=1</sub><sup>5</sup> ∑<sub>i∈Fⱼ</sub> L(y<sub>i</sub>, f<sub>−Fⱼ,θ</sub>(x<sub>i</sub>))"
)
p(
    "每个标签口径共 43 个配置，包含原始、均匀和单温度基线。仅分数池只允许原始分数、排序和候选数，扩展池允许加入文本统计。神经网络固定种子 42 决定主结果，另两个种子检查波动。开发集决定步数及模型后，全开发集重训，再比较独立测试划分。"
)
h("相对单温度的配对差值　·　负值有利")
table(
    ["语料", "扩展选型", "开发折外", "测试差值", "95% 区间"],
    [
        [
            names[n],
            lab(raw(n)["selected"]),
            num(z(n)["cv"]),
            f"{raw(n)['compare']['temp']['delta']:+.5f}",
            ci(raw(n)["compare"]["temp"]["ci"]),
        ]
        for n in NAMES
    ],
)
p(
    "固定已拟合模型，在相同样本上比较损失。重抽 5,000 次，每次按组有放回抽取并按句数重算分母。AISHELL 使用说话人，AliMeeting 使用会议，TALCS 使用前两段 ID，ASRU 测试缺少说话人标识，按句抽样。"
)
note(
    "**区间范围**　区间反映固定模型的测试抽样波动，未包含整套模型重选的不确定性。测试集已在前次研究中使用。本轮结果适合探索和复验，推广到新数据需要独立确认。",
    True,
)
small(
    "顺序与上表一致，开发集分组数依次为 5、8、105、1,010、40（多候选全量）。ASRU 开发取前五字符作为分组近似。逐项 99% 区间也保存在结果 JSON 中，便于对同一组五个语料做更保守的比较。"
)

page("第 04 章　/　PPT 52–61　·　偏差与方差", "低训练误差是否能稳定复现？")
lead(
    "固定回归模型与正则强度，温度基线随重抽样重新拟合。将开发组有放回重抽 200 次，每次重新拟合，再在相同测试句上预测。这样可以量化训练样本变化带来的波动。"
)
math(
    "B⁻¹ ∑<sub>b</sub> ‖p<sub>b</sub> − y‖² = ‖p̄ − y‖² + B⁻¹ ∑<sub>b</sub> ‖p<sub>b</sub> − p̄‖²"
)
small(
    "逐句计算后取平均。第一项包含标签噪声和系统误差，称为均值残差。没有真条件概率时，不能把它直接当作可识别的偏差平方。"
)
h("整组概率的训练抽样方差")
table(
    ["语料", "温度", "折线基", "加性样条＋", "核岭＋", "核岭＋均值残差"],
    [
        [names[n]]
        + [
            num(r["stability"][n][k]["variance"])
            for k in ["temp", "basis", "additive_text", "kernel_text"]
        ]
        + [num(r["stability"][n]["kernel_text"]["residual"])]
        for n in NAMES
    ],
)
h("样本内误差与乐观偏差的近似")
table(
    ["语料", "核岭＋训练", "折外误差", "折外 − 训练", "首选回归方差"],
    [
        [names[n]]
        + [num(r["stability"][n]["kernel_text"][k]) for k in ["train", "cv", "gap"]]
        + [num(r["stability"][n]["scalar"]["variance"])]
        for n in NAMES
    ],
)
small(
    "折外与训练的差距还包含各折训练量减少的影响，不能视为无偏的乐观度估计。首选回归使用二元损失，方差与前四列分开读。"
)
note(
    "AISHELL-2 开发集仅五个说话人，核岭的训练与折外差距达 0.01738。ASRU 和 TALCS 上温度方差接近零，原因是模型反复选择均匀概率。低方差也可能对应很弱的区分能力。"
)

page("第 05 章　/　PPT 63–72", "SVM 的分类间隔能否代表置信度？")
lead(
    "将最优名次视作类别。逐类拟合线性一对其余的软间隔 SVM，训练采用平方合页损失。对并列最优样本按标签份额加权。"
)
math(
    "min　½ ‖w‖² + C ∑<sub>i</sub> max(0, 1 − t<sub>i</sub> f(x<sub>i</sub>))²　　t<sub>i</sub> ∈ {−1, 1}"
)
p(
    "间隔的大小与类别后验概率没有固定换算关系。这里将各类别间隔乘以共同尺度，再做 softmax 和保序投影。C 取 0.001、0.1、10，尺度取 0.25、1、2、4、8，通过开发折联合选择。"
)
table(
    ["语料", "C / 尺度＋", "温度 BS", "SVM BS", "SVM＋ BS", "温度 ECE", "SVM＋ ECE"],
    [
        [
            names[n],
            z(n, "svm_text")["selected"],
            num(b(n, "temp")),
            num(b(n, "svm")),
            num(b(n, "svm_text")),
            pc(z(n, "temp")["ece"]),
            pc(z(n, "svm_text")["ece"]),
        ]
        for n in NAMES
    ],
)
small(
    "BS 对整个概率向量计分。ECE 对第一名使用十个等宽箱，逐箱计算平均概率与平均标签之差的绝对值，再按样本占比加权。"
)
h("以 AliMeeting 为例")
p(
    "SVM＋ 使整组 Brier 从 0.64909 降到 0.60122。同时，第一名的平均概率从 37.32% 升至 43.46%，远高于 9.43% 的实际命中率。第一名的 ECE 从 27.99% 上升到 34.04%。"
)
math("BS<sub>全组</sub> = (p₁ − y₁)² + ∑<sub>j&gt;1</sub> (p(j) − yⱼ)²")
p(
    "首项的均值约从 0.159 升至 0.199。后面各项的总误差下降得更多，整体仍然改善。单看总分会漏掉这个代价。"
)
note(
    "若下游使用整组候选，应同时看整组 Brier 与名次结构。若只需要原首选的可信度，直接预测该事件并单独验证。"
)

page("第 06 章　/　PPT 73–93", "不同语料的分数结构有多相似？")
lead(
    "从每个开发集的多候选句中等量抽取 150 条，共 750 条。嵌入过程中不使用最优标签或语料名，完成后才按语料上色。"
)
with np.load(OUT / "geometry-1.npz") as maps:
    fig(
        scatter({k: maps[k] for k in ["PCA", "t-SNE"]}, labels),
        "相同的扩展特征。左图保留高方差方向，右图优先保留近邻。两图分别缩放，不比较图间距离。",
    )
g = r["geometry"]
table(
    ["方法", "仅分数可信度", "扩展可信度", "仅分数同域率", "扩展同域率"],
    [
        [k]
        + [f"{g[i]['maps'][k][v]:.3f}" for v in ["trust", "domain"] for i in ["0", "1"]]
        for k in ["PCA", "MDS", "LLE", "SNE", "t-SNE"]
    ],
)
small(
    "可信度衡量二维近邻在原空间是否也接近。同域率统计十个最近邻中来自同一语料的比例。两项均取十邻居。它们不衡量 ASR 预测准确率。"
)
p(
    "PCA 前两轴解释分数特征 83.46% 的方差，加入文本后降至 55.19%。欧氏距离的经典 MDS 与中心化 PCA 在二维的成对距离通过数值一致性检查。LLE 用 30 邻居，SNE 和 t-SNE 的困惑度取 30。"
)
note(
    "原空间同域率从 42.00% 升至 58.48%，随机混合约为 20%。文本特征携带明显的语料信息。二维图只能提示分布有差异，不能分离录音环境、文本或模型来源的因果效应。"
)

page("第 07 章　/　PPT 94–98", "卷积、正则化和训练步数")
lead(
    "沿最高分到最低分排列候选，构造最长为四的序列。用两层宽度 3、通道数 16 的一维卷积学习相邻候选的关系。与同结构无 Dropout 版本和小型 MLP 比较。"
)
h("直接输出有序概率")
p(
    "网络为每个有效前缀输出非负权重，权重和为 1。第 j 个前缀代表前 j 名均分概率，其余为零。下式天然保序，精确同分再做块内均分。这里没有使用系统票数。"
)
math("pᵢ = ∑<sub>j≥i</sub> aⱼ / j　　pᵢ − pᵢ₊₁ = aᵢ / i ≥ 0")
matrix(
    ["mlp_text", "cnn0_text", "cnn_text", "kernel_text"],
    ["MLP＋", "CNN＋ 无丢弃", "CNN＋ 丢弃 20%", "核岭＋"],
)
a = r["learning"][two]["curves"]
fig(
    curve(
        [j["steps"] for j in a["cnn"]],
        [
            [v[k] for v in a[m]]
            for m, k in [
                ("cnn", "train"),
                ("cnn", "held"),
                ("cnn0", "held"),
                ("transformer", "held"),
            ]
        ],
        ["CNN 训练", "CNN 验证", "无丢弃验证", "双向注意力验证"],
    ),
    "AISHELL-2 开发集第一个分组折。纵轴为整组 Brier，横轴按记录点等距标出更新次数。展示训练动态，不用该单折选参数。",
)
small(
    "两层小卷积借鉴堆叠局部卷积的思路，未复现图像版 AlexNet 或 VGG。使用 AdamW、梯度裁剪，候选步数为 20、60、140、300。"
)
p(
    "这一折的双向注意力模型在 60 步附近验证误差较低，继续训练到 300 步反而升高。固定训练到最后一步可能掩盖早期学到的有效规律。"
)

page("第 08 章　/　PPT 46–47、99–104", "EM 与 VAE 能找到有用的潜变量吗？")
h("EM　用分差划分混合分布")
p(
    "对前两名对数分差拟合 1 至 6 个高斯分量。E 步计算后验责任度，M 步更新权重、均值和方差。每个分量按责任度加权选择温度，测试时对各分量的预测概率按责任度求和。"
)
math("AIC = −2ℓ + 2d　　BIC = −2ℓ + d log N　　d = 3M − 1")
table(
    ["语料", "AIC 分量", "BIC 分量", "温度 BS", "AIC 混合", "BIC 混合"],
    [
        [names[n]]
        + [z(n, m)["meta"]["k"] for m in ["gmm_aic", "gmm_bic"]]
        + [num(b(n, m)) for m in ["temp", "gmm_aic", "gmm_bic"]]
        for n in NAMES
    ],
)
small(
    "ℓ 是分差密度的总对数似然，d 为一维混合模型自由参数数。AIC、BIC 在训练折选择分量数，表中列出全开发集重拟合后的数量。有限混合的准则用于经验筛选。"
)
p(
    "ASRU 和 TALCS 的 BIC 分别选了 5 和 2 个分量。每个分量都选择无穷大温度，输出仍均匀。密度拟合更细无法保证候选预测收益。"
)
h("VAE　压缩整句候选特征")
p(
    "编码器输出三维对角高斯，训练时重参数化采样，测试取均值。预测头输出前缀权重。辅助目标为输入重构与标准正态先验正则，KL 只用于潜变量正则化。"
)
math("L = BS + 0.1 × MSE<sub>重构</sub> + 0.001 × KL(q(z|x) ‖ N(0,I))")
table(
    ["语料", "20 步重构", "300 步重构", "300 步潜变量 KL", "VAE＋ 测试 BS"],
    [
        [names[n]]
        + [num(r["learning"][n]["curves"]["vae"][i]["mse"]) for i in [3, -1]]
        + [f"{r['learning'][n]['curves']['vae'][-1]['kl']:.2f}", num(b(n, "vae_text"))]
        for n in NAMES
    ],
)
small(
    "重构误差和潜变量 KL 来自开发集第一个验证折。重构变好说明模型保留了输入结构，是否有助于判断最优名次仍需看测试 Brier。"
)

page("第 09 章　/　PPT 105–118", "注意力与条件扩散值得用吗？", True)
lead(
    "让注意力建模不同名次之间的联系，再检验生成式建模能否从噪声中恢复最优名次标签。所有网络只接收已有的候选特征。"
)
h("Transformer 与因果掩码")
p(
    "每条候选映射到 16 维向量，加可学习位置编码，使用一层双头自注意力。双向版本可读取所有有效名次，因果版本屏蔽后续名次，借用 GPT 的因果注意力机制。最终都通过前缀权重输出保序分布。没有调用预训练 GPT。"
)
h("条件扩散")
p(
    "把独热或分摊标签加噪，训练一个条件网络预测速度。令 θ 随 12 个时间步从 0 变到 π/2，推理时由固定的 16 个对偶噪声起点做确定性逆推。求样本均值后投影到保序单纯形。"
)
math("x<sub>t</sub> = cos θ · y + sin θ · ε　　v<sub>t</sub> = cos θ · ε − sin θ · y")
matrix(
    ["transformer_text", "causal_text", "diffusion_text", "kernel_text"],
    ["双向注意力＋", "因果注意力＋", "条件扩散＋", "核岭＋"],
)
h("随机初始化敏感性")
table(
    ["语料", "开发选网络", "三种子均值", "样本标准差", "对照非神经"],
    [
        [
            names[n],
            lab(raw(n)["deep"]),
            num(z(n, "deep")["mean"]),
            num(z(n, "deep")["std"]),
            num(b(n, "classic")),
        ]
        for n in NAMES
    ],
)
small(
    "用种子 42 的开发折外分数选网络类型，再报告同类型在 42、73、181 各自选步数的结果。最后一列是独立开发选出的非神经模型测试值。没有做种子集成。"
)
note(
    "仅有 2–4 个排序位置。若更复杂的网络未稳定超过校准基线，优先保留可解释且计算开销低的方案。此处的比较不代表大型语音或语言模型的能力。"
)

page("核心诊断　/　TOP CANDIDATE", "把“第一名是否最优”作为独立事件")
lead(
    "假设四个候选的原始第一名只有 5% 的机会最优。保序概率向量的第一项至少为 25%，单独一个二元预测器则可以诚实地报出 5%。二者回答的问题不同。"
)
math("q(x) = E[ 1{第一名最优} | x ]　　L<sub>top</sub> = N⁻¹ ∑ (qₙ − y(n,1))²")
p(
    "在开发集比较常数命中率、按候选数分组、线性 Ridge、加性样条和核岭回归。回归输出截断至 [0,1]。按二元 Brier 选择，使用主样本，不把标量重新归一化。"
)
table(
    ["语料", "开发选型", "常数 BS", "按 K 分组", "回归 BS", "相对改善"],
    [
        [
            names[n],
            lab(r["confidence"]["unique"][n]["selected"]),
            num(conf(n, "mean")["bs"]),
            num(conf(n, "count")["bs"]),
            num(conf(n)["bs"]),
            pc(1 - conf(n)["bs"] / conf(n, "mean")["bs"]),
        ]
        for n in NAMES
    ],
)
h("预测是否可靠，是否能区分难句？")
table(
    ["语料", "命中率", "均值预测", "等宽 ECE", "等频 ECE", "ROC AUC", "AP"],
    [
        [
            names[n],
            pc(conf(n)["rate"]),
            pc(conf(n)["avg"]),
            pc(conf(n)["ece"]),
            pc(conf(n)["ece_q"]),
            f"{conf(n)['auc']:.3f}",
            pc(conf(n)["ap"]),
        ]
        for n in NAMES
    ],
)
small(
    "AP 为按预测可信度从高到低计算的平均精确率，正例率是随机排序的参考水平。等频 ECE 按预测分位点分箱，重复值不拆。常数预测也可能有很低的 ECE，因此同时报告区分能力。"
)
p(
    "ASRU、TALCS 的预测均值仍高于实际命中率。以二元 Brier 衡量，改善幅度分别约为 15.1% 和 7.3%。TALCS 按组配对的差值 95% 区间为 "
    + ci(r["confidence"]["unique"]["TALCS"]["ci"]["mean"])
    + "。"
)
note(
    "主样本依赖参考答案筛选出“最优唯一”的句子。实际推理无法事先知道这件事。面向全量多候选句的应用，见第 17 页的重训基线与第 15 页的二阶段结果。",
    True,
)

page("补充诊断　/　CROSS-FITTING", "能否修正高置信组的过度自信？", True)
p(
    "使用开发集两层分组交叉验证。内层用折外预测拟合校正曲线，外层在原值、非负斜率线性映射、保序回归和三种带宽的局部均值之间按二元 Brier 选择。最后重拟合，报告开发集所选映射的测试结果。这是查看第一轮误差后追加的探索。"
)


def refined(n, mode):
    rec = r["refine"][n][mode]
    return rec["models"][rec["selected"]]


def mapping(n, mode):
    k = r["refine"][n][mode]["selected"]
    return {
        "identity": "不变",
        "isotonic": "保序回归",
        "local0.05": "局部 0.05",
        "local0.1": "局部 0.1",
        "local0.015": "局部 0.015",
        "affine": "仿射",
    }[k]


h("唯一最优子集　·　与第 14 页的首选预测比较")
table(
    ["语料", "开发选映射", "原 BS", "校正 BS", "原 ECE", "校正 ECE"],
    [
        [
            names[n],
            mapping(n, "unique"),
            num(conf(n)["bs"]),
            num(refined(n, "unique")["bs"]),
            pc(conf(n)["ece"]),
            pc(refined(n, "unique")["ece"]),
        ]
        for n in NAMES
    ],
)
fig(
    reliability(
        [
            (n, r["refine"][n]["unique"]["same_bins"], lim)
            for n, lim in [("ASRU", 0.24), ("TALCS", 0.18)]
        ]
    ),
    "横轴为实际命中率，纵轴为平均预测。空心圆与实心方块对应同一批句子。按原始预测分位点分组，重复值不拆。两图量程不同。",
)
q1 = r["refine"]["TALCS"]["unique"]["same_bins"][-1]
p(
    f"TALCS 原最高置信组共 {q1[0]:,} 句。预测从 {pc(q1[1])} 降到 {pc(q1[2])}，实际命中 {pc(q1[3])}。该语料整个唯一最优子集的 Brier 差值 95% 区间为 "
    + ci(r["refine"]["TALCS"]["unique"]["ci"])
    + "，包含零。"
)
h("多候选全量　·　并列也命中")
table(
    ["语料", "映射", "原 BS", "校正 BS", "校正 ECE", "差值 95% 区间"],
    [
        [
            names[n],
            mapping(n, "all"),
            num(conf(n, mode="hit")["bs"]),
            num(refined(n, "all")["bs"]),
            pc(refined(n, "all")["ece"]),
            ci(r["refine"][n]["all"]["ci"])
            if mapping(n, "all") != "不变"
            else "原值保留",
        ]
        for n in NAMES
    ],
)
small(
    "区间用 3,000 次配对重采样，固定已经训练好的映射。对 ASRU 全量和 AliMeeting 全量，折外验证保留原预测。"
)
page("输入消融　/　ABLATION", "分差、长度和英文占比各解释了什么？")
lead(
    "固定为高斯核岭回归，各变体独立在开发集选正则强度。只改变输入，保留同一批测试句与名次标签。下表不按测试结果重新选模型。"
)
for task, title in [
    ("top", "首选事件　·　二元 Brier"),
    ("order", "整组候选　·　多类 Brier"),
]:
    h(title)
    table(
        ["语料", "仅分数", "加长度", "加字母比", "加空串", "全部", "去分差"],
        [
            [names[n]]
            + [
                num(r["ablate"][n][task]["all"][m])
                for m in ["score", "len", "english", "empty", "full", "rank_text"]
            ]
            for n in NAMES
        ],
    )
small(
    "前三个增量列分别只在分数上加一组特征。“去分差”保留候选数、原始排名和文本统计。字母比为去空格后 ASCII 英文字母占比，不能直接解释为语音中英文时长比。"
)
p(
    "**AISHELL-2**　拿掉分差后，首选 Brier 从 0.17955 升至 0.23222，分差有用。**AliMeeting**　加入长度带来主要改善，加入所有文本特征没有进一步明显降低误差。"
)
p(
    "**ASRU**　首选任务仅加入字母比，Brier 从 0.03266 降到 0.03002。**TALCS**　加入长度后，整组 Brier 从 0.71763 降到 0.68743。两种混合语料依赖的信号不同。"
)
small(
    "变量可能相关，且删除输入时核尺度、基点映射与正则强度会重新估计。不能将单列差值解释为因果效应或相加。"
)

page("稳健性　/　TIES & GROUPS", "把并列最优的句子放回来")
lead(
    "上一轮与主表排除了并列最优样本。为了检验筛选效应，保留全部多候选句，重新训练、重新选型。这里的测试句数和标签含义均有变化。"
)
h("任务 A　多个最优候选各分得 1 / 最优数")
table(
    ["语料", "多候选", "并列率", "温度 BS", "扩展方案", "扩展 BS"],
    [
        [
            names[n],
            f"{base(n, 'all')['n']:,}",
            pc(1 - base(n)["n"] / base(n, "all")["n"]),
            num(b(n, "temp", "all")),
            lab(raw(n, "all")["selected"]),
            num(b(n, "selected", "all")),
        ]
        for n in NAMES
    ],
)
small(
    "平方误差使用分摊后的向量为标签。其绝对量级与独热标签不同，应在同一行比较温度与扩展方案。"
)
h("任务 B　第一名属于最优集合即算命中")
table(
    ["语料", "命中率", "常数 BS", "首选回归 BS", "ECE", "AP"],
    [
        [
            names[n],
            pc(conf(n, mode="hit")["rate"]),
            num(conf(n, "mean", "hit")["bs"]),
            num(conf(n, mode="hit")["bs"]),
            pc(conf(n, mode="hit")["ece"]),
            pc(conf(n, mode="hit")["ap"]),
        ]
        for n in NAMES
    ],
)
p(
    "ASRU 的命中率从主样本 3.62% 变为全量多候选的 10.20%，同时包含样本变化与标签定义变化。以同样的全量句子做分摊时，第一名平均标签为 5.26%。"
)
h("TALCS　额外隔离共同前缀")
p(
    "开发集和测试集有 1,004 个共同的两段 ID 前缀。将两者前缀的并集随机分成五组，各测试组仅使用其他组开发数据，内层再五折选型。唯一最优样本的核岭＋二元 Brier 从 0.01661 变为 0.01687，仍优于常数 0.01793。"
)
small("该复验限于回归模型集合。前缀用于近似数据关联，不能保证说话人完全独立。")

page("迁移与建议　/　DEPLOYMENT", "校准器能否直接换一个语料使用？")
lead(
    "固定核岭回归和扩展特征，在行所示源域开发集拟合首选事件。列所示目标域仅用于测试，不重新估计标准化参数、核尺度或权重。"
)
tr = r["robust"]["transfer"]
table(
    ["训练 ↓　测试 →"] + labels,
    [
        [names[n]]
        + [("**" + num(tr[n][t]) + "**" if t == n else num(tr[n][t])) for t in NAMES]
        for n in NAMES
    ],
)
small(
    "唯一最优子集的二元 Brier。粗体为同域对照。AISHELL-2 这里固定使用核岭，与第 14 页开发选出的加性样条不同。"
)
p(
    "将 AISHELL-2 的首选预测器直接迁移到 ASRU，Brier 达 0.48443，同域校准为 0.02961。每一列同域模型都更低。候选难度、文本分布、解码设置与录音条件同时变化，不能仅凭这个矩阵定位单一原因。"
)
h("适配结论　·　保序分布与置信度分开验证")
p(
    "AISHELL-2 的分差本身有用，折线基是有竞争力的起点。AliMeeting 优先比较长度特征和核岭。ASRU 的整组改善有限，TALCS 的首选预测需关注高置信区间。现有结果不支持直接共用一个中文校准器。"
)
h("在当前任务中如何选择")
p(
    "**若需要整组候选分布**，先做目标域温度与基函数对照，再验证文本增强。监控首选 ECE、零概率和并列情况。投影可能输出零，直接取对数会产生无穷值，进入概率乘积前需要另行验证平滑。"
)
p(
    "**若只需要置信度**，先定义“最优”或“并列也命中”。对全部多候选样本，建议采用包含并列命中的二元任务。单候选在集合内必然最优，但仍可能转写错误。"
)
p(
    "**若要解释分布失配**，应固定录音、候选生成方式和候选数，分别改变语言或声学条件。现有数据提供域相关证据，尚不能分离这些因素。"
)
note(
    "本报告不产生新的 WER 或 CER 改善结论。所有输出留在离线分析中，原始 ASR、REFLECT、融合权重和门控配置均保持原样。"
)

page("复现与资料　/　REPRODUCIBILITY", "如何复核这份报告", True)
lead(
    "结果来自 experiment/reflect-mi 独立工作树。课程章节和页码沿用用户提供的提纲。报告对照了各章方法，不推断未提供的课件正文。"
)
h("入口和文件")
p(
    "[完整复现说明]("
    + BASE
    + "docs/nemo-course/reproduce.md) 列出数据前置条件、脚本顺序、环境及检查命令。项目内的原始转写与分数缓存不随报告发布。"
)
p(
    "[逐模型表]("
    + BASE
    + "docs/nemo-course/metrics.csv) 共 710 行，含每个配置的开发折外损失、参数、测试 Brier、ECE、均匀输出比例和种子。[完整结果]("
    + BASE
    + "docs/nemo-course/results.json) 另含分组数、输入摘要、重采样区间、学习曲线、迁移和特征消融。"
)
doc.code(
    "python -m exp.tmp.audit_nemo_course_check --replay\npython -m exp.tmp.audit_nemo_course_summary\npython -m exp.tmp.audit_nemo_course_report"
)
small(
    "在上游数据准备与训练完成后，从工作树根目录运行。报告脚本读取已经固定的结果，不搜索新参数。"
)
h("核查记录")
p(
    "在 710 组向量预测中回放 6,409,454 条记录。120 个随机投影问题使用独立的前缀凸优化求解器复核。小型合成输入检查 129 组配置。对每个保存的概率向量核对归一化、非负、顺序、同分、填充位和理论下限。五组历史温度和折线基线均成功复现。"
)
h("模型与方法资料")
p(
    "[NVIDIA 中文 NeMo 模型卡](https://huggingface.co/nvidia/stt_zh_conformer_transducer_large) 给出训练语料与官方 CER。[Guo 等，2017](https://proceedings.mlr.press/v70/guo17a.html) 介绍温度校准。[概率校准文档](https://scikit-learn.org/stable/modules/calibration.html) 解释 Brier 的可靠性和区分能力。"
)
p(
    "实现参考 [SciPy 平滑样条](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.make_smoothing_spline.html)、[Nyström 核近似](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_approximation.Nystroem.html)、[SNE](https://proceedings.neurips.cc/paper_files/paper/2002/hash/6150ccc6069bea6b5716254057a194ef-Abstract.html) 和 [t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html)。"
)
p(
    "神经模型借鉴 [变分自编码](https://arxiv.org/abs/1312.6114)、[自注意力](https://arxiv.org/abs/1706.03762)、[条件去噪的基础模型](https://arxiv.org/abs/2006.11239)、[隐式逆推](https://arxiv.org/abs/2010.02502) 和 [速度参数化](https://arxiv.org/abs/2202.00512)。这里训练的是小型候选校准器。"
)
note(
    "**范围**　未使用提纲中划掉的 Logistic 回归、NMF 和 ICA。SNE 与 VAE 保留各自的内在散度项，没有使用 ASR 与 REFLECT 之间的 KL 门控。"
)
doc.write()
