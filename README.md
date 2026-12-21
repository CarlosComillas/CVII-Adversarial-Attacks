# Computer Vision II — Adversarial Attacks

Exam revision exercises based on Topic 6, Project 4, Final 2024 and the Extra Final.
These are **new, self-contained practice exercises**, not the official examination.
Each exercise can be studied independently. The code uses synthetic input tensors
and a tiny local classifier; no datasets, pretrained weights or external models are needed.
One Pixel Attack is intentionally excluded.

## Setup

Python 3.12 or 3.13 and uv are required.

~~~bash
uv sync
uv run pytest -v
~~~

Branches:

- **main** — student version with TODOs.
- **resuelto** — complete reference solutions, surrounded by
  `# ---------------------------`.

~~~bash
git clone -b resuelto https://github.com/CarlosComillas/CVII-Adversarial-Attacks.git
cd CVII-Adversarial-Attacks
uv sync
uv run pytest -v
~~~

You may use loops. Keep the supplied signatures, docstrings and tests unchanged.
All images use float tensors in the interval [0,1]. White-box methods take a batch
of images [B,C,H,W] and labels [B]; black-box methods work on one image [C,H,W]
at a time (the model receives a batch). The model is provided and is already
in evaluation mode. Do not update its parameters.

## Exercises

Suggested practice scores are independent (not an official grading rubric).

| Exercise | Source file | Points | Test file |
|---|---|---:|---|
| 1 — FGSM | src/fgsm.py | 2 | tests/test_fgsm.py |
| 2 — PGD | src/pgd.py | 3 | tests/test_pgd.py |
| 3 — Carlini-Wagner | src/carlini_wagner.py | 4 | tests/test_carlini_wagner.py |
| 4 — Simplified Boundary Attack | src/boundary_simple.py | 5 | tests/test_boundary_simple.py |
| 5 — Orthogonal Boundary Attack | src/boundary_orthogonal.py | 4 | tests/test_boundary_orthogonal.py |
| 6 — Proposal Distribution Attack | src/proposal_distribution.py | 3 | tests/test_proposal_distribution.py |

Recommended order: 1, 2, 4, 6, 5, 3.

---

## Exercise 1: Fast Gradient Sign Method (2 points)

Implement a single-step white-box attack. Let $f(x)$ be the model logits,
$y$ the true or original label, and $\varepsilon$ the perturbation budget.

Untargeted:

$$x_{\mathrm{adv}}=\operatorname{clip}_{[0,1]}(x+\varepsilon\,\operatorname{sign}(\nabla_x L(f(x),y))).$$

Targeted (use the desired class $t$ as the label):

$$x_{\mathrm{adv}}=\operatorname{clip}_{[0,1]}(x-\varepsilon\,\operatorname{sign}(\nabla_x L(f(x),t))).$$

Complete:

- **`_get_perturbations` (1 point):** compute cross-entropy, obtain the
  gradient with respect to the input, take its sign and scale it by epsilon.
  Return only the perturbation. Do not modify the input or accumulate parameter gradients.
- **`perturb_img` (1 point):** call the previous method, apply the
  perturbation, clamp and detach the result.

~~~bash
uv run pytest tests/test_fgsm.py -v
~~~

## Exercise 2: Projected Gradient Descent (3 points)

Extend FGSM to multiple iterations. Let $\alpha$ denote step size and
$\varepsilon$ denote the **total** L-infinity budget around the original
image, not around the previous iterate.

$$x_0=\Pi(x+u),\qquad u\sim U(-\varepsilon,\varepsilon)$$

$$x_{k+1}=\Pi\left(x_k+\alpha\operatorname{sign}(\nabla_{x_k} L(f(x_k),y))\right)$$

The projection is element-wise:

$$\Pi(z)=\operatorname{clip}_{[0,1]}\left(x+\operatorname{clip}_{[-\varepsilon,\varepsilon]}(z-x)\right).$$

For targeted attacks replace the plus sign by a minus and use the desired class.

Complete:

- **`_project` (0.75 points):** project the candidate onto the feasible set,
  keeping the original image as reference.
- **`_initialize` (0.75 points):** implement optional uniform random initialization.
- **`perturb_img` (1.5 points):** iterate exactly the requested number of steps,
  refreshing the input gradient each iteration. Return the final projected iterate
  (no early stopping or best-loss search in this exercise).

~~~bash
uv run pytest tests/test_pgd.py -v
~~~

## Exercise 3: Carlini-Wagner (4 points)

Implement a simplified gradient-based L2 variant using a fixed trade-off
constant $c$, rather than the full algorithm's search over $c$.

$$x_{\mathrm{adv}}(w)=\frac{\tanh(w)+1}{2}$$

$$J(w)=\|x_{\mathrm{adv}}(w)-x\|_2^2+c\,g(x_{\mathrm{adv}}(w)).$$

For untargeted and targeted attacks respectively, with logits $Z$:

$$g_{\mathrm{untargeted}}=\max\left(Z_y-\max_{j\ne y} Z_j,-\kappa\right)$$

$$g_{\mathrm{targeted}}=\max\left(\max_{j\ne t} Z_j-Z_t,-\kappa\right).$$

Complete:

- **`_to_image` (0.5 points):** map the optimization variable to [0,1].
- **`_classification_term` (1.5 points):** compute one margin per sample,
  excluding the given class from the competing maximum.
- **`perturb_img` (2 points):** initialize $w$ with the inverse tanh of the
  scaled input (avoid infinities); optimize $w$ using Adam, not model weights.
  Track the smallest L2 successful candidate separately for each batch item.
  Return the original image for any item without a valid result.

~~~bash
uv run pytest tests/test_carlini_wagner.py -v
~~~

## Exercise 4: Simplified Boundary Attack (5 points)

This is inspired by the 2024 final. Only predicted class labels are required.
Start with a random adversarial input and gradually approach the source.
The random direction here is not required to be orthogonal.

$$\eta\sim\mathcal N(0,I),\qquad
\eta_{\mathrm{scaled}}=s\frac{\eta}{\|\eta\|_2}.$$

$$z=x_{\mathrm{curr}}+\eta_{\mathrm{scaled}},\qquad
x_{\mathrm{cand}}=\operatorname{clip}_{[0,1]}((1-\alpha) z+\alpha x).$$

Complete:

- **`_initialize_perturbed_img` (0.5 points):** sample uniform random inputs
  until the predicted label meets the adversarial criterion; enforce a maximum
  number of trials.
- **`_sample_eta` (0.75 points):** Gaussian noise, whole-image L2 normalization
  and scaling.
- **`_project_onto_boundary` (0.75 points):** interpolate toward the original.
  This is a source-directed proposal, not an exact decision-boundary projection.
- **`fit` (3 points):** initialize or validate the supplied adversarial image,
  iterate proposals, accept only adversarial candidates with lower L2 distance
  (this distance check is an additional practice condition), and decay eta_scale
  by eta_factor each iteration.

~~~bash
uv run pytest tests/test_boundary_simple.py -v
~~~

## Exercise 5: Orthogonal Boundary Attack (4 points)

Inspired by the extra exam. Start with a supplied adversarial image and use
the provided query counter. Count each evaluated image as one query.

Define the current displacement $r=x_{\mathrm{curr}}-x$,
radius $R=\|r\|_2$ and direction $\hat r=r/R$.

$$\eta_\perp=\eta-(\eta^\top\hat r)\hat r$$

$$d=\delta R\frac{\eta_\perp}{\|\eta_\perp\|_2}$$

$$z=x+R\frac{r+d}{\|r+d\|_2}.$$

The tangent $d$ is orthogonal to $r$. The projected candidate $z$ is at
distance $R$ from the original **before clipping**. An inward step is:

$$x_{\mathrm{cand}}=x_{\mathrm{curr}}+\epsilon(x-x_{\mathrm{curr}}).$$

Complete:

- **`orthogonal_proposals` (1.2 points):** sample count Gaussian directions
  with the supplied generator, remove the radial component, normalize, scale and
  project back onto the sphere. Return both tangents and candidates before clipping.
- **`_step_toward_source` (1 point):** attempt inward steps without exceeding
  the query budget. On success multiply epsilon by 1.5 (maximum 1); on failure
  halve it. If all trials fail, keep the current image.
- **`attack` (1.8 points):** validate initial labels, generate bounded batches,
  query labels and compute the adversarial proposal success ratio. Increase
  delta by 1.5 if the ratio exceeds 0.5; halve it if below 0.2. Select the
  nearest valid proposal (accept with a small numerical tolerance), then try an
  inward step. Return the final image, counts, labels and distance.
  Stop at the iteration, query or distance limit.

~~~bash
uv run pytest tests/test_boundary_orthogonal.py -v
~~~

## Exercise 6: Proposal Distribution Attack (3 points)

The most general decision-based accept/reject loop. A provided callback samples
a perturbation $\eta$, **not a complete image**.

$$x_{\mathrm{cand}}=x_{\mathrm{curr}}+\eta.$$

Let $D(z)=\|z-x\|_2$. By default accept only when:

- The candidate is inside [0,1].
- The classifier satisfies the requested adversarial criterion.
- $D(x_{\mathrm{cand}})<D(x_{\mathrm{curr}})$.

If require_improvement=False, omit only the distance rule.

Complete **`attack` (3 points)**:

1. Classify source and initialization, then validate them. These are two queries.
2. Seed a torch.Generator on the input device.
3. Draw a perturbation and reject out-of-bounds inputs without querying.
4. Evaluate valid inputs and update the current image only when accepted.
5. Stop at any configured limit. Return the final image and query/iteration statistics.

~~~bash
uv run pytest tests/test_proposal_distribution.py -v
~~~

---

## Quick reference

| Method | Model access in these exercises | Main operation |
|---|---|---|
| FGSM | Gradients | One signed gradient step |
| PGD | Gradients | Multiple signed steps + projection |
| C&W | Gradients and logits | Optimize input variable + margin loss |
| Simplified Boundary | Labels | Random proposal + interpolation |
| Orthogonal Boundary | Labels | Tangent proposal + inward step |
| Proposal Distribution | Labels | Generic accept/reject loop |

**Targeted:** predicted class equals the requested target.  
**Untargeted:** predicted class differs from the original label.

Use these exercises for local study of robustness, not against external systems.
