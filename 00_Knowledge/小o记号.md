---
aliases:
  - "Little o notation"
  - "Little-oh notation"
  - "小 o 记号"
student_os: knowledge-atom
atom_id: CS-ASYM-004
atom_type: definition
status: source-checked
part_of:
  - "[[渐近记号与算法复杂度.canvas]]"
requires:
  - "[[无穷极限与无穷远极限]]"
leads_to:
  - "[[对数慢于正幂]]"
  - "[[幂函数慢于指数函数]]"
related:
  - "[[严格大O不等于小o]]"
  - "[[渐近比较的符号与零点边界]]"
---

<!-- bilingual-en:start -->
# Little o notation
<!-- bilingual-en:end -->
*小 o 记号*

> [!example] A smaller share as the input grows · 输入越大，占比越小
> <!-- bilingual-en:start -->
> Compare the terms $n$ and $n^2$ at the same input size. At $n=10$, $n$ is one tenth of $n^2$. At $n=100$, it is one hundredth. The ratio is $1/n$, which can become as small as you like by taking $n$ large enough. We write $n=o(n^2)$.
> <!-- bilingual-en:end -->
>
> 在相同的输入规模下比较 $n$ 和 $n^2$。$n=10$ 时，$n$ 占 $n^2$ 的十分之一。$n=100$ 时，只占百分之一。比值是 $1/n$，只要把 $n$ 取得足够大，占比就可以任意小。记作 $n=o(n^2)$。

<!-- bilingual-en:start -->
For eventually strictly positive functions $f,g$ on the same input domain, **little o notation** $f=o(g)$ means $f(n)/g(n)\to0$ as $n\to\infty$. It says that $f$ becomes negligible relative to $g$, not merely bounded by one constant multiple of $g$.
<!-- bilingual-en:end -->

对同一输入域上最终严格为正的函数 $f,g$，**小 o 记号** $f=o(g)$ 表示 $f(n)/g(n)\to0$（$n\to\infty$）。它说 $f$ 相对于 $g$ 可以忽略，而不只是被 $g$ 的某一个常数倍控制。

<!-- bilingual-en:start -->
Here $n$ tends to infinity through a common unbounded domain, for example the positive integers. “Eventually positive” requires both $f(n)$ and $g(n)$ to stay positive beyond some cutoff. The [[无穷极限与无穷远极限|limit at infinity]] says that choosing a target share $\varepsilon$ gives a cutoff after which the ratio stays at most that share.
<!-- bilingual-en:end -->

这里的 $n$ 在同一个无上界的定义域中趋向无穷，例如正整数。“最终严格为正”指从某个阈值起 $f(n)$ 和 $g(n)$ 都大于零。[[无穷极限与无穷远极限|无穷远极限]]的要求是：选定目标占比 $\varepsilon$ 后，能找到一个阈值，使之后所有输入都满足这个占比要求。

$$
f=o(g)
\quad\Longleftrightarrow\quad
\forall\varepsilon>0\;\exists N_\varepsilon\;\forall n\ge N_\varepsilon:
\quad f(n)\le\varepsilon g(n).
$$

<!-- bilingual-en:start -->
The threshold may depend on the requested precision $\varepsilon$, but cannot vary with $n$ once $\varepsilon$ is fixed. For example, $n=o(n^2)$ because $1/n\to0$, whereas $2n$ is not $o(n)$ because its ratio is always two. Taking $\varepsilon=1$ shows that little o implies [[大O记号|big O]].
<!-- bilingual-en:end -->

阈值可以依赖你要求的精度 $\varepsilon$，但不能在固定 $\varepsilon$ 后随 $n$ 改变。例如 $n=o(n^2)$，因为比值 $1/n\to0$；而 $2n$ 不是 $o(n)$，因为比值恒为 2。取 $\varepsilon=1$ 即见 $o(g)$ 蕴含[[大O记号|大 O 上界]] $O(g)$。

<!-- bilingual-en:start -->
For the opening example, a share of at most $1\%$ works for all $n\ge100$. A share of at most $0.1\%$ works for all $n\ge1000$. In general, $n\ge1/\varepsilon$ gives $1/n\le\varepsilon$. This is why the example satisfies the statement for every $\varepsilon>0$.
<!-- bilingual-en:end -->

回到开头的例子，$n\ge100$ 时占比至多 $1\%$，$n\ge1000$ 时至多 $0.1\%$。一般地，$n\ge1/\varepsilon$ 就有 $1/n\le\varepsilon$，所以任取正的目标占比都能找到阈值。

<!-- bilingual-en:start -->
“Strictly smaller” cannot be replaced by one-way big O: $f=O(g)$ and $g\notin O(f)$ need not imply $f=o(g)$; see [[严格大O不等于小o|strict big O versus little o]]. For signed remainders, $r=o(g)$ commonly means $|r|/g\to0$ with eventually positive $g$, equivalently $r/g\to0$. See [[渐近比较的符号与零点边界|sign and zero boundaries]].
<!-- bilingual-en:end -->

“严格更小”不能只解释为单向大 O：$f=O(g)$ 且 $g\notin O(f)$ 仍可能不满足 $f=o(g)$，见 [[严格大O不等于小o]]。带符号余项常用 $r=o(g)$ 表示 $|r|/g\to0$，其中 $g$ 最终正；这与 $r/g\to0$ 等价，详见 [[渐近比较的符号与零点边界]]。

<!-- bilingual-en:start -->
The limit point can also be finite. In [[微分|differentials]], $r(h)=o(h)$ as $h\to0$ means $|r(h)|/|h|\to0$ through nonzero $h$. For $r(h)=h^2$, this ratio is $|h|$, which goes to zero from either side.
<!-- bilingual-en:end -->

极限也可以在有限点取。[[微分]]中，$h\to0$ 时写 $r(h)=o(h)$，表示在 $h\ne0$ 时有 $|r(h)|/|h|\to0$。例如 $r(h)=h^2$ 时，比值为 $|h|$，从零的两侧靠近都会趋于零。

<!-- bilingual-en:start -->
## Sources and verification
<!-- bilingual-en:end -->

## 来源与核验

<!-- bilingual-en:start -->
- [[01_Math/07-Mathematics for Computer Science/MIT_OCW_6.042J_Materials/01_Session_Readings/MIT6_042JS15_Session24.pdf#page=1|MIT Session 24, printed pp. 528–529, PDF pp. 1–2]], Definition 13.7.1 and Lemma 13.7.7, supports the zero-ratio definition, power example and implication to big O. The denominator is explicitly eventually positive. The quantifiers unpack convergence to zero, which is equivalent for a signed ratio and its absolute value.
<!-- bilingual-en:end -->

- [[01_Math/07-Mathematics for Computer Science/MIT_OCW_6.042J_Materials/01_Session_Readings/MIT6_042JS15_Session24.pdf#page=1|MIT Session 24，印刷页 528–529，PDF 页 1–2]]，Definition 13.7.1、Lemma 13.7.7：支持比值趋零、幂函数例及小 o 蕴含大 O。本文明确分母最终正，量词形式由零极限定义展开；有符号零极限与绝对值零极限等价。

<!-- bilingual-en:start -->
- [Hunter, *Introduction to Real Analysis*, §4.1.2](https://www.math.ucdavis.edu/~hunter/m125a/intro_analysis_ch4.pdf#page=6), printed p. 43 and Proposition 4.10 on p. 44: little o for the remainder in a differentiable approximation at a finite point.
<!-- bilingual-en:end -->

- [Hunter，《Introduction to Real Analysis》，§4.1.2](https://www.math.ucdavis.edu/~hunter/m125a/intro_analysis_ch4.pdf#page=6)，印刷页 43 和 44 页命题 4.10：核对有限点处可微近似的余项小 o 记法。
