# Oil-Pipeline-Batch-Scheduling-Optimization

To be updated further

The project currently has two versions of the black-box model and corresponding execution files: a normal version and a tight version.

The normal version is the base case. It reaches Step 3 and passes with a YES, which can't verify the validity of the iterative optimization structure we designed for this problem, as shown in ch2_flowchart.png.

To further test the workflow, we created a tight version by modifying the setup, such as using a smaller time window and shifting time window, so that the model cannot pass Step 3 directly. The goal is to find a case where the algorithm completes at least one full iteration cycle before eventually identifying a feasible solution.

It is a MILP problem with Gurobi solver.
