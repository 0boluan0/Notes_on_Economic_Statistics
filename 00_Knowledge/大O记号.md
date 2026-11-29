---
aliases:
  - Big O notation
student_os: knowledge-atom
atom_id: CS-ASYM-001
atom_type: definition
status: source-checked
requires:
  - "[[输入规模]]"
part_of:
  - "[[渐近记号与算法复杂度.canvas]]"
related:
  - "[[渐近比较的符号与零点边界]]"
leads_to:
  - "[[大Θ记号]]"
  - "[[渐近界的统一常数]]"
---

<!-- bilingual-en:start -->
# Big O notation
<!-- bilingual-en:end -->

*大 O 记号*

> [!example] The upper bound $4n^2$ · 上界
> <!-- bilingual-en:start -->
> An algorithm uses $n^2+3n$ operations on an input of size $n$. For every $n\ge1$, the extra $3n$ is at most $3n^2$, so the whole count stays below or equal to $4n^2$. **Big O** records this upper bound on growth. The benchmark is $g(n)=n^2$, the fixed multiplier is $C=4$, and the guarantee starts at $N=1$.
> <!-- bilingual-en:end -->
>
> 设输入规模为 $n$ 时，算法执行 $n^2+3n$ 次操作。对所有 $n\ge1$，额外的 $3n$ 至多是 $3n^2$，所以总次数不超过 $4n^2$。**大 O**记录的就是这个增长上界。用来比较的函数是 $g(n)=n^2$，固定倍数取 $C=4$，从 $N=1$ 起保证成立。

<!-- bilingual-en:start -->
The input size $n$ measures the amount of input, such as the number of entries in a list. It can be chosen differently for another problem. See [[输入规模|input size]].
<!-- bilingual-en:end -->

输入规模 $n$ 衡量输入有多大，例如列表有多少项。问题变了，规模的选法也可能变。参见[[输入规模]]。

<!-- bilingual-en:start -->
For functions $f,g$ on the same input domain tending to infinity and eventually strictly positive, **big O notation** $f=O(g)$ means that constants $C>0$ and $N$, independent of the input, exist such that $f(n)\le Cg(n)$ for every $n\ge N$. Inputs may be integers or real numbers. “Eventually” allows an initial bounded interval to be ignored.
<!-- bilingual-en:end -->

对定义在同一个趋向无穷的输入域上、且最终严格为正的函数 $f,g$，**大 O 记号** $f=O(g)$ 表示存在与输入无关的常数 $C>0$ 和阈值 $N$，使所有 $n\ge N$ 都满足 $f(n)\le Cg(n)$。输入可以是正整数，也可以是实数；“最终”允许忽略有限的初始区间。

$$
f=O(g)
\quad\Longleftrightarrow\quad
\exists C>0\;\exists N\;\forall n\ge N:\ f(n)\le Cg(n).
$$

<!-- bilingual-en:start -->
For example, $f(n)=3n^2+7n+4\le14n^2$ for $n\ge1$, so $f=O(n^2)$. The same function is also $O(n^3)$: big O gives an upper bound, not necessarily a tight one. Use [[大Θ记号|big Theta notation]] to retain both upper and lower bounds.
<!-- bilingual-en:end -->

例如 $f(n)=3n^2+7n+4$：对 $n\ge1$ 有 $f(n)\le14n^2$，所以 $f=O(n^2)$。同一函数也满足 $O(n^3)$；大 O 给的是上界，不声称这个上界紧。要同时保留上下界，用 [[大Θ记号]]。

<!-- bilingual-en:start -->
An upper bound compares two functions. [[最坏情况复杂度|Worst-case complexity]] first chooses a function by looking at the most expensive input of each size. Big O can bound that function, or it can bound an already chosen best-case or average-case function.
<!-- bilingual-en:end -->

上界是在比较两个函数。[[最坏情况复杂度]]先在同一规模的输入里找最费工的情况，由此选定一个成本函数。大 O 可以给这个函数设上界，也可以给已经选定的最好或平均情况函数设上界。

<!-- bilingual-en:start -->
The equals sign is conventional; the explicit set notation is $f\in O(g)$ because $O(g)$ is a class of functions satisfying the bound. This is not numerical equality and does not imply $g=O(f)$. See [[渐近界的统一常数|uniform constants in asymptotic bounds]] for the quantifier order and [[渐近比较的符号与零点边界|sign and zero boundaries]] for extensions beyond positive functions.
<!-- bilingual-en:end -->

这里的等号是约定写法；更明确的集合写法是 $f\in O(g)$，因为 $O(g)$ 表示满足该约束的一类函数。它不是普通数值等式，不能据此反写 $g=O(f)$。常数与阈值的量词顺序见 [[渐近界的统一常数]]；带符号或有零点的函数见 [[渐近比较的符号与零点边界]]。

<!-- bilingual-en:start -->
## Sources and verification
<!-- bilingual-en:end -->

## 来源与核验

<!-- bilingual-en:start -->
- [[01_Math/07-Mathematics for Computer Science/MIT_OCW_6.042J_Materials/01_Session_Readings/MIT6_042JS15_Session24.pdf#page=3|MIT Session 24, printed p. 530, PDF p. 3]], Definition 13.7.9, supports the constant-and-threshold definition, eventual domination and polynomial bounds. Printed p. 532 (PDF p. 5) supports treating the notation as a relation rather than reversible equality. This note uses a common eventually-positive domain; magnitude extensions are separate. The numerical example is checked directly.
<!-- bilingual-en:end -->

- [[01_Math/07-Mathematics for Computer Science/MIT_OCW_6.042J_Materials/01_Session_Readings/MIT6_042JS15_Session24.pdf#page=3|MIT Session 24，印刷页 530，PDF 页 3]]，Definition 13.7.9：支持常数与阈值定义、最终控制及多项式上界；印刷页 532（PDF 页 5）支持关系记号不能按普通等式倒写。本文采用最终正函数的共同语境，幅度扩展另列；数值例由不等式直接核验。
