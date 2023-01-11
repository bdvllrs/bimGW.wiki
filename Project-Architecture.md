# Folder architecture
The project uses [PytTorch Lightning](https://www.pytorchlightning.ai/), a framework based on PyTorch.

## `./bim_gw`
This folder contains all modules and utilities related to the core of the project.

### `./bim_gw/datasets`
Link to the dataset classes (Dataset class, [LightningDataModule](https://pytorch-lightning.readthedocs.io/en/latest/data/datamodule.html), ...) Each dataset has its own folder. For now, only `./bimg_gw/datasets/simple_shapes` is fully implemented and experimented with.

For more information about datasets, see [Dataset](https://github.com/bdvllrs/bimGW/wiki/Dataset).

### `./bim_gw/modules`
Contains all PyTorch Lightning modules. VAE, language modules, GW, ...

### `./bim_gw/scripts`
Some generic scripts to train the unimodal modules and the Global Workspace.

### `./bim_gw/utils`
A lot of utility functions.

## `./config`
Contains the configuration files written in YAML format. For more information, see [Configuration](https://github.com/bdvllrs/bimGW/wiki/Configuration).

## `./scripts`
Contains all scripts related to the project.

What's the difference between `./bim_gw/scripts` and `./scripts`? 
> The scripts in `./scripts` are standalone and can be run directly if the configuration files are properly set. On the other hand, the scripts in `./bim_gw/scripts` require you to set all configuration arguments.
> This allows users that installed the package using pip can still train models with a minimal amount of code.

Useful scripts will be detailed in the relevant future sections.

## `./slurm`
Script to launch jobs on a SLURM cluster. For more information, see [Using SLURM](https://github.com/bdvllrs/bimGW/wiki/Using-SLURM).

## Up next
[← Getting started](https://github.com/bdvllrs/bimGW/wiki/Getting-started) | [Configuration →](https://github.com/bdvllrs/bimGW/wiki/Configuration)