# Q-Margin Results

Official examples for the paper:

> **Beyond CosFace: Analysing Sparsity-Inducing Losses in Speaker Verification**  
> Ladislav Mošner, Dimitrios Koutsianos, Themos Stafylakis

This work provides a theoretical and empirical analysis of **Q-Margin**, a sparsity-inducing loss function derived from the Fenchel–Young / α-divergence framework for speaker verification. We show that CosFace emerges as a special case of Q-Margin when α → 1, and we study the interaction between sparsity, model capacity, and dataset scale.

## Highlights

- Theoretical proof connecting **CosFace** and **Q-Margin**
- Analysis of sparsity-inducing predictive distributions
- Extensive experiments on VoxCeleb benchmarks
- Strong improvements in low-FAR operating regions
- Investigation of gradient starvation effects in low-capacity models
- Fine-tuning strategies for SSL-based speaker encoders

---

## ResNet34 Results

Training dataset: **VoxCeleb2 dev**

<table>
  <thead>
    <tr>
      <th rowspan="2">m</th>
      <th rowspan="2">s</th>
      <th rowspan="2">α</th>
      <th colspan="3">Vox1-O</th>
      <th colspan="3">Vox1-E</th>
      <th colspan="3">Vox1-H</th>
    </tr>
    <tr>
      <th>EER</th>
      <th>MinDCF</th>
      <th>FRR@0.1</th>
      <th>EER</th>
      <th>MinDCF</th>
      <th>FRR@0.1</th>
      <th>EER</th>
      <th>MinDCF</th>
      <th>FRR@0.1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0.2</td>
      <td>32</td>
      <td>1.0</td>
      <td>1.12</td>
      <td>0.117</td>
      <td>5.69</td>
      <td>1.23</td>
      <td>0.139</td>
      <td>6.71</td>
      <td>2.26</td>
      <td>0.217</td>
      <td>13.31</td>
    </tr>
    <tr>
      <td>0.1</td>
      <td>20</td>
      <td>1.25</td>
      <td>1.19</td>
      <td>0.134</td>
      <td>6.71</td>
      <td>1.32</td>
      <td>0.141</td>
      <td>6.78</td>
      <td>2.34</td>
      <td>0.213</td>
      <td>13.31</td>
    </tr>
    <tr>
      <td>0.1</td>
      <td>10</td>
      <td>1.5</td>
      <td>1.13</td>
      <td>0.120</td>
      <td>5.75</td>
      <td>1.26</td>
      <td>0.141</td>
      <td>6.32</td>
      <td>2.26</td>
      <td>0.204</td>
      <td>12.09</td>
    </tr>
    <tr>
      <td>0.1</td>
      <td>5</td>
      <td>2.0</td>
      <td>1.13</td>
      <td>0.119</td>
      <td>5.81</td>
      <td>1.26</td>
      <td>0.136</td>
      <td>6.33</td>
      <td>2.25</td>
      <td>0.203</td>
      <td>12.24</td>
    </tr>
  </tbody>
</table>

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{mosner2026-qmargin,
  title={Beyond {CosFace}: Analysing Sparsity-Inducing Losses in Speaker Verification},
  author={Mo{\v{s}}ner, Ladislav and Koutsianos, Dimitrios and Stafylakis, Themos},
  booktitle={Proceedings of Odyssey 2026},
  year={2026}
}