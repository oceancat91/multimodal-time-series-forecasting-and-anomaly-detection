# Does an unexpected response on one stream improve another stream's forecast?

## Research question

We study a forecast issued after a time bin closes. The outcome is the number of archived records on stream $i$ in the single bin $t+h$. The model can read counts and text up to $t$. An alarm for bin $t$ uses its observed count and a forecast issued at $t-1$. This ordering separates a precursor from a contemporaneous description of the outcome.

[VoT](https://arxiv.org/abs/2603.15452) combines historical context for event reasoning with text alignment and frequency-domain fusion. [MindTS](https://arxiv.org/abs/2603.21612) uses time–text alignment and condensed cross-modal reconstruction for detection. [When Does Text Inform?](https://arxiv.org/abs/2609.11282) studies how to evaluate predictive information in annotations. The empirical question here concerns the **direction and size of a forecast update**. Does a large innovation on a lexically related stream justify changing a pending forecast? We use a lexical proxy for a shared event. No ground-truth event identity is supplied.

## Mechanism

Write $v_{it}$ for an L2-normalized hashed bin vector. Subtract the mean of the preceding week, keep its positive part, and L2-normalize again to obtain $q_{it}$. The zero vector remains zero. The local text features include persistence, cross-stream overlap and a retrieval estimate. Retrieve four previous bins from one to seven days ago, ranked by cosine similarity. Estimate the response by averaging their observed log-count changes over horizon $h$, with weights proportional to similarity to the fourth power and a small denominator floor. The one-day minimum age ensures all retrieved responses have matured.

Use a discounted online ridge fit to predict the one-step log count $u_{it}=\log(1+y_{it})$. Let $z_{it}$ be the signed one-step error divided by 0.2 plus its preceding seven-day mean absolute error, clipped to $[-6,6]$. This first-stage innovation is available after $t$ closes. For lags $\ell\in\{0,1,3\}$ define

$$
a_{ij,t,\ell}=\mathbf 1[i\ne j]\langle q_{it},q_{j,t-\ell}\rangle^2,\qquad
w_{ij,t,\ell}=\frac{a_{ij,t,\ell}}{0.1+\sum_k a_{ik,t,\ell}}.
$$

The next forecast receives both $\sum_j w_{ij,t,\ell} z_{j,t-\ell}$ and $\sum_j w_{ij,t,\ell}|z_{j,t-\ell}|$. For a single stream the model uses self lags 1 and 3 only. Permuting weights within the eligible neighbors preserves their multiset. A separate control distributes their total mass evenly. These comparisons separate the amount of match evidence from the identity of a matching source. The architecture uses count-derived innovations as feedback. Alarm labels never enter forecasting.

## Exact attribution of absolute error

For a baseline $b$, candidate $c$ and realized count $y$, define $e=y-b$ and $d=c-b$. The gross distance moved is $M=|d|$. Let $W=|d|\mathbf 1[ed\le0]$ and $O=(|d|-|e|)_+\mathbf 1[ed>0]$. Then

$$
|y-b|-|y-c| = M-2W-2O.
$$

When the update points away from the target, its entire magnitude adds to absolute error. A correctly directed update gains its full magnitude up to the target. Beyond it, each additional unit reverses one unit of apparent gain. These three cases prove the identity, including a zero baseline error. It remains exact after averaging with the same positive scaling weights. The decomposition describes paired predictions. It does not establish that text caused an error.

## An online shrinkage rule with delayed observations

For a stream and horizon let $b_t$ denote the online ridge prediction and let $c_t$ be a proposed correction model's count prediction. At time $t$, access past issues $s$ from the last 14 days of matured pairs through $t-h$. Minimize

$$
\sum_s |y_{s+h}-b_s-\alpha(c_s-b_s)|,\qquad 0\le\alpha\le1.
$$

Terms with $c_s=b_s$ are constant. Every other term equals $|c_s-b_s|$ times the absolute distance from $\alpha$ to $(y_{s+h}-b_s)/(c_s-b_s)$. The one-sided derivatives straddle zero at a weighted median. Projecting the lower weighted median onto $[0,1]$ yields a constrained minimizer. If all weights vanish, choose zero. The predictor issues $b_t+\alpha_t(c_t-b_t)$. This solves the observed window exactly. Out-of-window benefit is an empirical question.

Two recent preprints motivate a stringent control for this step. [Huang, Ma and Michailidis](https://arxiv.org/abs/2609.31960) study certificate-driven online calibration under shift. [Kim et al.](https://arxiv.org/abs/2609.29096) combine forecasts using matured losses under delayed outcomes. Those approaches already address when to trust a correction. Here the distinguishing test is whether the identity of a text-matched peer remains useful after the numerical comparator gets the same opportunity to adapt. This study does not benchmark either preprint's implementation.

The proof is a standard property of weighted absolute deviation. Its role is to specify an auditable decision rule. A second implementation checks the signs of both directional derivatives without sorting residual ratios. The controlled comparison is between identically updated models with and without the proposed event features.
