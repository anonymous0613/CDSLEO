# CDSLEO

This repository contains the MATLAB implementation of the competitive dual surrogate learning evolutionary optimizer (CDSLEO) described in the manuscript

**Competitive Dual Surrogate Learning Evolutionary Optimization for Large-Scale Expensive Optimization Problems**

This copy is provided for anonymous peer review. It includes the optimizer and the CEC 2013 large-scale benchmark experiments.

The main script, `test.m`, runs CDSLEO. The files `rbf_train.m` and `rbf_predict.m` train and evaluate the winner and loser surrogates. The benchmark functions, search bounds, and instance data are provided in `benchmark_func.m`, `getXBounds.m`, and `datafiles/`, respectively.

Please follow these steps to run the experiments.

1. Use MATLAB R2023b with Statistics and Machine Learning Toolbox for `lhsdesign`. The RBF training and prediction routines are included in this repository.

2. Extract the repository and open the folder containing `test.m` in MATLAB. Keep `datafiles/` in the same folder as the script.

3. Set the parameters at the beginning of `test.m`. The default configuration runs F1–F3 five times each. For the benchmark experiments, set `timeOfRun = 25`. The population size is 100, the database capacity is 500, and each round uses 20 generations of surrogate-assisted evolution.

4. Run the 15 CEC 2013 problems in two groups. Set `dim = 1000` and `FunRunNum = [1:12, 15]` for the first group, then set `dim = 905` and `FunRunNum = [13, 14]` for the overlapping problems. In each case, set `funNum` to the number of selected functions (13 and 2, respectively).

5. Create the results folder before running the script. In the MATLAB Command Window, run

   ```matlab
   if ~isfolder('output_surrogate_2013_1')
       mkdir('output_surrogate_2013_1')
   end
   run('test.m')
   ```

   The script writes one text file per function in `output_surrogate_2013_1/`. Each file records the best fitness every 1,000 true evaluations. Use the entry labeled `FEs: 10000` for the 10,000-evaluation comparison. Running the same configuration again overwrites its output files.

The CEC 2013 benchmark code and data remain subject to their original licensing terms.
