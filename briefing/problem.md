# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

The central challenge in computational materials discovery is finding thermodynamically stable crystal structures efficiently. Density Functional Theory (DFT) calculations can accurately assess whether a crystal structure is stable (i.e., lies on or near the convex hull of thermodynamic stability), but DFT is computationally expensive — evaluating a single candidate structure can take hours. Random or prototype-based structure generation methods have extremely low success rates (typically <1% yield structures on the convex hull), meaning the vast majority of expensive DFT calculations are wasted on unstable candidates.

The question is: **how can we design a screening pipeline that maximizes the fraction of candidates that turn out to be thermodynamically stable after DFT validation, so that each DFT calculation is more likely to yield useful new materials?**

## Why It Matters

Discovering new stable materials is foundational to technological progress — from better batteries and solar cells to superconductors and catalysts. The bottleneck has shifted from "can we compute properties?" to "can we find candidates worth computing?" Improving the success rate of candidate generation directly accelerates materials discovery by orders of magnitude.

## Success Criteria

A successful solution should:
1. **Maximize hull proximity**: A high fraction of DFT-validated candidates should have formation energies within 100 meV/atom of the convex hull (the standard threshold for thermodynamic accessibility).
2. **Maintain diversity**: The pipeline should generate structurally and compositionally diverse compounds, not just variations of a few prototypes.
3. **Be computationally tractable**: The screening/filtering step must be much faster than DFT, otherwise the pipeline offers no advantage.
4. **Scale to large candidate pools**: The method should handle millions of candidate structures efficiently.

## Key Metric

The primary metric is the **success rate**: the fraction of DFT-validated structures whose distance to the convex hull (E_hull) is below a threshold. Common thresholds are:
- E_hull < 1 meV/atom: on the convex hull (thermodynamically stable)
- E_hull < 50 meV/atom: very close to stable (metastable)
- E_hull < 100 meV/atom: near stable (synthesizable under mild conditions)

A solution that achieves 99% of candidates within 100 meV/atom is vastly superior to one achieving only 36%.
