## Generalities
The configuration files are placed in the `config` folder.

In the project, to load the configuration, use
```python
from bim_gw.utils.utils import get_args

args = get_args(debug=False, additional_config_files=None, cli=True)
```
[OmegaConf](https://omegaconf.readthedocs.io/en/2.3_branch/) is used to build the configuration.

When calling `get_args`, several sources are [merged together](https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#merging-configurations) to obtain the final arguments:
1. `config/main.yaml` (versioned);
2. `config/local.yaml` if it exists (not versioned, you will need to create it);
3. `config/debug.yaml` if `debug=True` and if the file exists (not versioned, you will need to create it);
4. additional config files provided in `additional_config_files=["path/to/config.yaml", "../specific_config.yaml"]`;
5. arguments coming from `sys.argv` if `cli=True`.

The priority of arguments is given by this specific order. This means that the value of an argument provided by CLI will override one in `config/local.yaml`, which will override one in `config/main.yaml`.

You can see `main.yaml` as the default value of the configuration, `local.yaml` are the local argument of the project instance, and CLI arguments are specific to one particular run.

## Config values
The default configuration file `main.yaml` is commented, so most values should be self-explanatory.

Configuration values for specific modules will be documented in the associated chapter in the following. 

In the wiki, the "dot" notation will be used to refer to nested values. For example, with

```yaml
vae:
  batch_size: 1024
  optim: 
    lr: 1e-4  # learning rate
```

`vae.batch_size` and `vae.optim.lr` refer in the configuration above to the batch size and learning rate respectively.
This reflects how you would access the parameter in the `args` variable in Python using OmegaConf.

Note that in wandb, this is not the case and a "/" instead of "." is used. Also, all parameters are prepended by "parameters/". For example, `vae.optim.lr` becomes `parameters/vae/optim/lr`.

## Up next
[← Project Architecture](https://github.com/bdvllrs/bimGW/wiki/Project-Architecture) | [Using trained models →](https://github.com/bdvllrs/bimGW/wiki/Using-trained-models)