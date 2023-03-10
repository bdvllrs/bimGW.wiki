To launch scripts on SLURM, we use the [auto-sbatch](https://github.com/bdvllrs/auto-sbatch) tool.

A unique script is located in `slurm/launch.py`, which can schedule any script in the `scripts` folder on the cluster.

If the configuration is set properly, scheduling a job is as easy as:
```bash
python slurm/launch.py
```

## Configurations

```yaml
slurm:
  script: train  # which script to start (without .py).
  python_environment: "path/to/virtualenv/bimGW"  # path to the virtual environment. 
  # Before scheduling the run, the project code and config will be copied to a working directory for reproducibility.
  # path to the folder where all copies will be made.
  run_work_directory: "path/to/run/directory/bimGW"
  pre_modules:  # loaded modules to make the sbatch script. 
    - python/3.8.5
  run_modules:  # loaded modules during the scheduled run.
    - python/3.8.5
    - cuda/11.5
  # srun command used in the generated sbatch script.
  command: python "{script_name}" "devices={num_gpus}" {all_params} "checkpoints_dir='{checkpoints_dir}'"  
  slurm:  # slurm related arguments given to sbatch.
      "-J": "name_of_job"
      "-N": 1  # number of nodes
      "-n": 5  # number of tasks
      "--ntasks-per-node": 5
      "--ntasks-per-core": 1
      "--time": "5:00:00"
      "--mem": 40000
      "--mail-user": "john.doe@example.com"
      "--mail-type": "END"
      "--output": "path/to/store/logs/%j.log"
```

## Grid search
You may want to do a grid search to perform some ablations.
It can easily be done by adding the `slurm.grid_search` argument


```yaml
slurm:
  script: train
  ...
  grid_search: ['losses.coefs.cycles', 'losses.coefs.demi_cycles']  # tells that we will do a grid-search on these parameters
  slurm:
      "-J": "name_of_job"
      ...
      "--output": "path/to/store/logs/%A_%a.log"
      "--array": "auto"  # start an array job. "auto" is automatically filled with the number of runs in the grid search.

losses:
  coefs:
    cycles: [0., 0.1, 1., 10.]  # instead of a single value, a list of all options for the grid-search
    demi_cycles: [0., 0.1, 1., 10.]
    translation: 1.
    contrastive: 0.
```

When calling `slurm/launch.py`, you can add CLI parameters to override some options.

## Typical bash commands
### Ablation vision-attribute model

```bash 
export expName="train_gw_attr" && \
export seed="0" && \
export propLabels="[0.0001,0.002,0.001,0.02,0.01,0.2,0.1,1.]" && \
export selectedDomains="['v','attr']" && \
export coefOptions="[0.,0.1,1.,10.]"
export gridSearchParams="['losses.coefs.cycles','losses.coefs.demi_cycles','losses.coefs.contrastive','global_workspace.prop_labelled_images']" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.translation=1." "losses.coefs.contrastive=[0.,0.1]" "global_workspace.prop_labelled_images=$propLabels" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.supervision=0." "losses.coefs.contrastive=[0.1]" "global_workspace.prop_labelled_images=$propLabels" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.supervision=0." "losses.coefs.contrastive=[0.]" "global_workspace.prop_labelled_images=[1.]" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams"
```

### Ablation vision-text model

```bash 
export expName="train_gw_t" && \
export seed="0" && \
export propLabels="[0.0001,0.002,0.001,0.02,0.01,0.2,0.1,1.]" && \
export selectedDomains="['v','t']" && \
export coefOptions="[0.,0.1,1.,10.]"
export gridSearchParams="['losses.coefs.cycles','losses.coefs.demi_cycles','losses.coefs.contrastive','global_workspace.prop_labelled_images']" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.translation=1." "losses.coefs.contrastive=[0.,0.1]" "global_workspace.prop_labelled_images=$propLabels" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.supervision=0." "losses.coefs.contrastive=[0.1]" "global_workspace.prop_labelled_images=$propLabels" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams" && \
python3 slurm/launch.py "slurm.slurm.-J=$expName" "seed=$seed" "losses.coefs.demi_cycles=$coefOptions" "losses.coefs.cycles=$coefOptions" "losses.coefs.supervision=0." "losses.coefs.contrastive=[0.]" "global_workspace.prop_labelled_images=[1.]" "global_workspace.selected_domains=$selectedDomains" "slurm.slurm.--array='auto'" "slurm.grid_search=$gridSearchParams"
```

## Synchronizing wandb logs
On some clusters (jean-zay, calmip for example) there is no internet access for the computing nodes, so wandb cannot upload the logs on the website live.

At the end of the runs, go to the wandb directory (the one defined in the config `loggers[k].args.save_dir`, where k is the index of the WandbLogger) and use:

```bash
wandb sync --sync-all
```
to synchronize everything, or

```bash
wandb sync wandb/offline-run_YYYYMMDD_*
```
to synchronize every run that started on a specific day (YYYY for the year, MM for the month, DD for the day).

Then, use 
```bash
wandb sync --clean
```

to clean synced run from the directory. Wandb creates many files, which must be cleaned once uploaded to the wandb servers.
Here is more information on `wandb sync`: [https://docs.wandb.ai/ref/cli/wandb-sync](https://docs.wandb.ai/ref/cli/wandb-sync).

## Tidy up
The experiments generate a lot of artifacts:
* copy of the project file and config
* model checkpoints
* wandb logs

When the runs are complete, you can use the `slurm/compress.py` file to compress the experiment files into a tar.gz archive.
First, ensure you have set the `slurm.run_work_directory` in the config file; otherwise, provide it as an extra argument to the following command with the same value used for the `slurm/launch.py`.

```bash
python3 slurm/compress.py ['--before=<int>'] ['--after=<int>'] ['-n=<name>'] [-d] [--dry-run]
```

Options:
* `'--before=<int>'` Compresses run IDs before the given number,
* `'--after=<int>'` Compresses run IDs after the given number,
* `'-n=<name>'` Name of the compressed file. Defaults to "compressed_{datetime.now()}".
* `-d` Deletes the experiment folders after compressing them.
* `--dry-run` Performs a dry-run (shows what will happen without doing it).


## Up next
[← Making Plots](https://github.com/bdvllrs/bimGW/wiki/Making-plots)