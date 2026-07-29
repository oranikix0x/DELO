\# DELO on Square-Function Regression



A controlled proof-of-concept investigating whether jointly learning parameter updates during distribution expansion can produce solutions with better extrapolation than standard Adam training.



<p align="center">
  <img src="figures/square_grid.png"
       alt="DELO square-function regression grid"
       width="100%">
</p>



\## Overview



Neural networks can fit a function accurately inside their training interval while learning very different behaviours outside it. This experiment asks whether the \*\*training trajectory itself\*\* can be learned and modified to produce a model that generalises better beyond the observed domain.



The task is deliberately simple:



\\\[

f(x)=x^2

\\]



The model is trained only on:



\\\[

x\\in\[-0.2,0.2]

\\]



and evaluated across:



\\\[

x\\in\[-1,1].

\\]



The experiment combines two components:



\- \*\*Distribution Expansion Scheduling (DES):\*\* training begins on a narrow central interval and gradually expands to the complete training interval.

\- \*\*Learned Optimizer (LO):\*\* a jointly trained model predicts parameter updates and is allowed to influence the trajectory of the task model.



Their combination is referred to here as \*\*DELO\*\*.



The central question is not merely whether the LO can imitate Adam. It is whether the coupled model–optimizer dynamics can reach a solution with better extrapolation.



\## Method



At every training batch, Adam proposes an update for the task model. The learned optimizer is trained online to predict useful parameter updates from the current task-model parameters.



The applied update is a mixture:



\\\[

\\Delta\\theta

=

(1-w)\\Delta\\theta\_{\\text{Adam}}

\+

w\\Delta\\theta\_{\\text{LO}},

\\]



where \\(w\\) is the \*\*LO update weight\*\*.



\- \\(w=0\\): pure Adam

\- \\(0<w<1\\): Adam/LO mixture

\- \\(w=1\\): pure learned update



The LO output is zero-initialised. It therefore begins by predicting no update and gradually acquires influence as it learns. There is no separate Adam-only warm-up phase.



The LO is trained jointly with the task model. This coupling is intentional: as the LO changes the task model’s trajectory, it also changes the future trajectory from which it learns.



\## Experimental regimes



Four regimes are compared:



| Regime | Training distribution | Parameter update |

|---|---|---|

| \*\*Standard Adam\*\* | Full training interval from the first batch | Pure Adam |

| \*\*Best full-training LO/Adam mix\*\* | Full training interval from the first batch | Best Adam/LO mixture |

| \*\*Best expansion-only Adam\*\* | Gradually expanding training interval | Pure Adam |

| \*\*Best DELO\*\* | Gradually expanding training interval | Best Adam/LO mixture |



Here, \*\*full training\*\* means that the complete interval \\(\[-0.2,0.2]\\) is available from the beginning. It does not mean that the run uses only the learned optimizer.



All runs use the same total budget of \*\*1,564 training batches\*\*.



\## Results



The grid sweeps:



\- the fraction of each task-model update supplied by the LO;

\- the number of batches used to reach the complete training interval;

\- three random seeds per configuration.



Each cell in the main figure reports mean validation MSE ± sample standard deviation across seeds.



| Regime | Selected configuration | Validation MSE |

|---|---:|---:|

| Standard Adam | LO weight \\(0\\), full training from start | \\(1.899\\times10^{-2}\\pm1.400\\times10^{-2}\\) |

| Best full-training LO/Adam mix | LO weight \\(0.80\\) | \\(8.658\\times10^{-3}\\pm9.325\\times10^{-3}\\) |

| Best expansion-only Adam | 10 expansion batches, LO weight \\(0\\) | \\(1.642\\times10^{-2}\\pm3.245\\times10^{-3}\\) |

| \*\*Best DELO\*\* | \*\*500 expansion batches, LO weight \\(0.90\\)\*\* | \*\*\\(1.932\\times10^{-3}\\pm7.300\\times10^{-4}\\)\*\* |



Within this sweep, the best DELO configuration achieved approximately \*\*89.8% lower mean validation MSE than standard Adam\*\*.



The result also cannot be explained by either component in isolation:



\- allowing an LO/Adam mixture without expansion improved over standard Adam, but did not match DELO;

\- expanding the distribution while retaining pure Adam did not produce the same improvement;

\- the strongest result occurred when distribution expansion and learned updates were combined.



\## Representative learned functions



<p align="center">
  <img src="figures/representative_grid.png"
       alt="Representative learned square functions for the four training regimes"
       width="100%">
</p>



Each panel shows the best configuration within one regime after the same 1,564-batch training budget.



The dashed vertical lines in scheduled runs show the original training interval. Behaviour outside those bounds is extrapolation rather than interpolation.



The four panels correspond to:



1\. \*\*Standard Adam:\*\* pure Adam with the full training interval available immediately.

2\. \*\*Best DELO:\*\* both expansion duration and LO/Adam mixture are allowed to vary.

3\. \*\*Best full-training LO/Adam mix:\*\* the best mixture when the full training interval is available from the beginning.

4\. \*\*Best expansion-only Adam:\*\* the best expansion schedule while retaining pure Adam updates.



\## Reproduction



Install the project dependencies:



```bash

pip install -r requirements.txt

```



Run the square-function grid:



```bash

python grid\_search\_cumulative.py \\

&#x20; --train-file train.py \\

&#x20; --wm-update-weights 0 0.7 0.8 0.9 0.91 0.92 0.93 0.94 0.95 0.96 0.97 0.98 0.99 1 \\

&#x20; --expansion-batches 10 20 50 100 150 200 350 500 750 1000 1250 1564 \\

&#x20; --epochs 2 \\

&#x20; --train-size 100000 \\

&#x20; --batch-size 128 \\

&#x20; --alpha 0.0001 \\

&#x20; --train-begin -0.2 \\

&#x20; --train-end 0.2 \\

&#x20; --test-begin -1 \\

&#x20; --test-end 1 \\

&#x20; --lr 0.003 \\

&#x20; --function square \\

&#x20; --weight-growth 1.005 \\

&#x20; --replay-buffer-size 1024 \\

&#x20; --replay-batch-size 128 \\

&#x20; --replay-recent-size 32 \\

&#x20; --replay-random-size 96 \\

&#x20; --replay-updates-per-step 1 \\

&#x20; --replay-buffer-mode priority \\

&#x20; --replay-input-noise-ratio 1

```



Add `--resume` to continue an interrupted grid without rerunning completed configurations.



\## Replay configuration



The learned optimizer uses:



\- a replay capacity of 1,024 state–update pairs;

\- priority-based replay retention;

\- 32 recent and 96 older replay examples per update;

\- one LO training update after every task-model batch;

\- parameter-input noise with an expected norm equal to the target-update norm;

\- no Adam-only warm-up;

\- no predicted-update norm clipping.



These settings are part of the evaluated configuration rather than claims of universal optimality.



\## Interpretation



This experiment provides an \*\*existence proof\*\*, not evidence that DELO is universally superior.



The result suggests that there are joint learned-optimizer and distribution-expansion configurations that reach solutions with substantially better extrapolation than:



\- standard Adam;

\- learned updates without expansion;

\- or expansion without learned updates.



A possible interpretation is that distribution expansion creates a structured adaptation trajectory, while the learned optimizer modifies how the model follows that trajectory. The present experiment does not yet establish the mechanism.



\## Limitations



\- The experiment studies one small MLP and one target function.

\- Hyperparameters were selected using the reported validation metric rather than a separate model-selection split.

\- The method is sensitive to the LO mixture, expansion duration, and other joint-training choices.

\- The result does not establish robustness across architectures or functions.

\- The full evaluation interval contains both the training interval and extrapolation regions; future experiments should report those regions separately.

\- The learned optimizer remains trained from Adam-generated target updates and is not an entirely independent optimizer.

\- Larger-scale transformer experiments are ongoing.



The appropriate conclusion is therefore:



> On this controlled square-function task, there exist DELO configurations that generalise substantially better than the tested standard-training and single-component baselines.



\## Repository structure



```text

.

├── README.md

├── train.py

├── grid\_search\_cumulative.py

├── results.csv

├── square\_grid.png

├── representative\_grid.png

├── requirements.txt

└── runs/

```



The `runs/` directory is optional and may be excluded from Git when it contains large checkpoints or intermediate outputs.



\## Status



This is an exploratory research project. The next step is to test whether the same jointly learned adaptation dynamics transfer to algorithmic transformers and, eventually, world models.



\## License



MIT

