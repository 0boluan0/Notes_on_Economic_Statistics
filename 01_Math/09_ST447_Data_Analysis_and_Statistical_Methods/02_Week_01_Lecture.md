<!-- bilingual-en:start -->
# ST447 Lecture 01 — Introduction to statistical inference
<!-- bilingual-en:end -->

ST447 第一讲 · 统计推断导论

<!-- bilingual-en:start -->
## 2.3.0 Sample mean and sample variance
<!-- bilingual-en:end -->

样本均值与样本方差

<!-- bilingual-en:start -->
### Variability of the sample mean
<!-- bilingual-en:end -->

样本均值的波动

<!-- bilingual-en:start -->
For an independent, identically distributed (i.i.d.) sample with population mean $\mu$ and finite variance $\sigma^2$, the sample mean has expectation $\mu$ and variance $\sigma^2/n$. Larger samples give means that are more tightly concentrated around $\mu$.
<!-- bilingual-en:end -->

对来自同一总体的独立同分布样本，样本均值的期望是总体均值 $\mu$，方差是总体方差 $\sigma^2$ 除以样本量 $n$。样本越大，换一批样本重算的均值就越集中在 $\mu$ 附近。

<!-- bilingual-en:start -->
In the Jobs data, the mean salary of the 253 graduates is $47.12648$ thousand pounds. That is one observed mean, $\bar x$. To study how the result varies across samples, let $X_i$ denote the $i$th salary before observation and write $\bar X_n=\frac1n\sum_{i=1}^n X_i$. The population variance $\sigma^2$ measures the spread of **individual salaries**. The variance of $\bar X_n$ measures the spread of **whole-sample means**.
<!-- bilingual-en:end -->

课堂的 253 份工资只给出一次算出来的均值 $\bar x=47.12648$（千英镑）。大写的 $\bar X_n$ 表示换一批同样大小的样本就重算一次的均值。$\sigma^2$ 衡量**个人工资之间**的差异，$\operatorname{Var}(\bar X_n)$ 衡量**一批人的平均工资**在重复抽样时的波动。

<!-- bilingual-en:start -->
Linearity gives $\mathbb E[\bar X_n]=\frac1n\sum_i\mathbb E[X_i]=\mu$. To find the variance, the factor $1/n$ is squared. Independence makes each covariance between distinct observations zero, so the variance of the sum is the sum of the $n$ individual variances.
<!-- bilingual-en:end -->

期望把 $n$ 个 $\mu$ 平均，仍是 $\mu$。算方差时，均值外的 $1/n$ 要平方，独立性则让不同观测之间的协方差为零，所以分子里只剩 $n$ 项 $\sigma^2$。

$$
\operatorname{Var}(\bar X_n)
=\frac{1}{n^2}\sum_{i=1}^n\operatorname{Var}(X_i)
=\frac{n\sigma^2}{n^2}
=\frac{\sigma^2}{n}.
$$

<!-- bilingual-en:start -->
Because the mean is centred at $\mu$, its expected squared error is $\mathbb E[(\bar X_n-\mu)^2]=\sigma^2/n$. A miss of more than any fixed tolerance $\varepsilon>0$ contributes at least $\varepsilon^2$ to that squared error. Thus the probability of missing the tolerance tends to zero, which gives [[00_Knowledge/依概率收敛|convergence in probability]] to $\mu$.
<!-- bilingual-en:end -->

$\bar X_n$ 的期望恰好是 $\mu$，所以它到真值的平均平方距离就等于它的方差。固定一个容忍误差 $\varepsilon$，每次超出这个误差都至少贡献 $\varepsilon^2$ 的平方误差。平均平方误差随 $n$ 趋零，超差概率也趋零。

$$
\begin{aligned}
\mathbb P(|\bar X_n-\mu|>\varepsilon)
&\le \frac{\mathbb E[(\bar X_n-\mu)^2]}{\varepsilon^2}\\
&=\frac{\sigma^2}{n\varepsilon^2}\longrightarrow 0.
\end{aligned}
$$

<!-- bilingual-en:start -->
### Limit of the sample variance
<!-- bilingual-en:end -->

样本方差的极限

<!-- bilingual-en:start -->
For an i.i.d. sample with finite variance, the sample variance $S_n^2$ converges in probability to the population variance $\sigma^2$. Rewrite the sum of squared deviations to get an average to which the law of large numbers applies.
<!-- bilingual-en:end -->

在独立同分布且总体方差有限的抽样下，样本方差 $S_n^2$ 依概率收敛到总体方差 $\sigma^2$。要找到这个极限，先把平方离差的总和改写成能分别取极限的量。

<!-- bilingual-en:start -->
Each term $(X_i-\bar X_n)^2$ uses the same $\bar X_n$, calculated from the entire sample. For a direct application of the i.i.d. law of large numbers we want terms calculated one observation at a time. Expanding the square gives a cross term $-2\bar X_n\sum_i X_i=-2n\bar X_n^2$ and a last term $n\bar X_n^2$. Their sum is $-n\bar X_n^2$. Factoring out $n/(n-1)$ leaves an ordinary average of $X_i^2$ inside the parentheses.
<!-- bilingual-en:end -->

每项平方离差都用到了同一个 $\bar X_n$。展开平方后，用 $\sum_i X_i=n\bar X_n$ 合并交叉项和最后一项，再把 $n/(n-1)$ 提到外面。括号里的第一项这才是「每人各自把工资平方，再求平均」。

$$
\begin{aligned}
S_n^2
&=\frac{1}{n-1}\sum_{i=1}^n(X_i-\bar X_n)^2\\
&=\frac{n}{n-1}
  \left(\frac1n\sum_{i=1}^n X_i^2-\bar X_n^2\right).
\end{aligned}
$$

<!-- bilingual-en:start -->
The $X_i^2$ are i.i.d., and $\mathbb E[X_1^2]=\sigma^2+\mu^2$ is finite. The finite-mean [[00_Knowledge/弱大数定律|weak law of large numbers]] therefore gives convergence in probability of their average to $\mathbb E[X_1^2]$. From the sample-mean result, $\bar X_n$ tends in probability to $\mu$. Squaring is continuous, so $\bar X_n^2$ tends in probability to $\mu^2$. The multiplier $n/(n-1)$ tends to $1$. Slutsky combines the three limits. The resulting difference is the population variance because expanding $\mathbb E[(X_1-\mu)^2]$ gives $\mathbb E[X_1^2]-2\mu\mathbb E[X_1]+\mu^2=\mathbb E[X_1^2]-\mu^2$.
<!-- bilingual-en:end -->

$X_i^2$ 仍是独立同分布，且它的期望 $\mathbb E[X_1^2]$ 有限，所以平方工资的平均值依概率趋于总体二阶矩。上一条已经得到 $\bar X_n\to_P\mu$，平方是连续函数，因此 $\bar X_n^2\to_P\mu^2$。用 Slutsky 合并这两个极限和趋于 $1$ 的系数。最后，把总体方差的定义 $\mathbb E[(X_1-\mu)^2]$ 展开，中间项和最后一项合起来正好是 $-\mu^2$。

$$
S_n^2\xrightarrow{P}
1\cdot\bigl(\mathbb E[X_1^2]-\mu^2\bigr)=\sigma^2.
$$

<!-- bilingual-en:start -->
### The divisor in the sample variance
<!-- bilingual-en:end -->

样本方差的分母

<!-- bilingual-en:start -->
Dividing by $n-1$ makes the sample variance unbiased for $\sigma^2$. When we centre the observations at the fitted sample mean, the sum of squares is smaller in expectation by exactly $\sigma^2$ than when we centre at the true mean.
<!-- bilingual-en:end -->

除以 $n-1$ 后，样本方差的期望恰好等于总体方差。原因是中心从真均值 $\mu$ 换成由同一批数据估出来的 $\bar X_n$ 时，平方离差和的期望少了一个 $\sigma^2$。

<!-- bilingual-en:start -->
Compare the two centres directly. Write $X_i-\mu=(X_i-\bar X_n)+(\bar X_n-\mu)$, then square and sum. The cross term is $2(\bar X_n-\mu)\sum_i(X_i-\bar X_n)$ and vanishes because the deviations from the sample mean add to zero. The squared shift of the centre is counted once per observation.
<!-- bilingual-en:end -->

把「到真均值的距离」拆成「到样本均值的距离」加上「两个中心之间的距离」。平方后，中间的交叉项含有 $\sum_i(X_i-\bar X_n)=0$。最后一项是同一个中心偏移的平方，一共出现 $n$ 次。

$$
\sum_{i=1}^n(X_i-\mu)^2
=\sum_{i=1}^n(X_i-\bar X_n)^2+n(\bar X_n-\mu)^2.
$$

<!-- bilingual-en:start -->
The left-hand sum has expectation $n\sigma^2$. The expected squared shift of the sample mean is its variance $\sigma^2/n$, so the last term has expectation $\sigma^2$. This leaves $(n-1)\sigma^2$ for the sum centred at the sample mean. Dividing by $n-1$ gives $\mathbb E[S_n^2]=\sigma^2$ for each $n\ge2$.
<!-- bilingual-en:end -->

对等式取期望。左边是 $n\sigma^2$。回到第一条，$\mathbb E[(\bar X_n-\mu)^2]=\sigma^2/n$，乘上 $n$ 正好是 $\sigma^2$。把这部分移到左边，围绕样本均值的平方离差和便只剩 $(n-1)\sigma^2$ 的期望。

$$
\begin{aligned}
\mathbb E\!\left[\sum_i(X_i-\bar X_n)^2\right]
&=n\sigma^2-n\cdot\frac{\sigma^2}{n}\\
&=(n-1)\sigma^2.
\end{aligned}
$$

<!-- bilingual-en:start -->
In the salary example, all 253 observations enter the sum. With the salary column stored as `s`, R's `var(s)` divides the sum by 252 and returns $46.83315$ in squared thousands of pounds. The divisor sets the finite-sample expectation. The factor $253/252$ illustrates the correction whose general form $n/(n-1)$ tends to one in the consistency proof.
<!-- bilingual-en:end -->

课堂例子里，253 份工资都参与平方离差和的计算，R 的 `var(s)` 用 252 作分母，得到 $46.83315$（单位是千英镑的平方）。**无偏性看固定 $n$ 时的期望，一致性看 $n$ 增大时的概率极限。**

<!-- bilingual-en:start -->
## Sources
<!-- bilingual-en:end -->

来源与核验

[[01_Math/09_ST447_Data_Analysis_and_Statistical_Methods/2026_Course_Materials/02_Lecture_Notes/ST447 - Chapter 02 - Introduction to Statistical Inference.pdf#page=22|Chapter 2, pp. 22–25]]

<!-- bilingual-en:start -->
Sample-mean variance, convergence and the sample-variance identity. The proof for the divisor uses the variance on page 22 and the centring identity on page 25.
<!-- bilingual-en:end -->

样本均值的方差、收敛及样本方差的改写。分母的无偏性推导使用第 22 页的均值方差和第 25 页的中心化恒等式。

[Lecture 01, 01:36–01:45](https://echo360.org.uk/lesson/G_612db9fd-ba26-4d63-8c64-ee319adfeb9c_9b271fae-9a76-4028-9e1b-31674347207c_2026-10-02T15:00:00.000_2026-10-02T17:00:00.000/classroom)

<!-- bilingual-en:start -->
The lecture captions locate the discussion of sample-mean convergence, sample variance and its divisor.
<!-- bilingual-en:end -->

据课堂字幕定位样本均值的收敛、样本方差及分母讨论。

[[01_Math/09_ST447_Data_Analysis_and_Statistical_Methods/2026_Course_Materials/02_Lecture_Notes/ST447 - Chapter 02 - Introduction to Statistical Inference.pdf#page=5|Chapter 2, p. 5]]

<!-- bilingual-en:start -->
The Jobs salary data and R output. The numerical results were recalculated from the original data.
<!-- bilingual-en:end -->

Jobs 工资样本及 R 输出，数值用原始数据重算。
