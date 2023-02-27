For the entire model, several checkpoints are required:
* the checkpoints of the unimodal network
* the checkpoint of the GW model

When using our scripts, you can provide the path to the VAE or LM in `global_workspace.{vae_checkpoint, lm_checkpoint}`, and the path to the GW mode in `checkpoint`.

## How to load the model
```python
from bim_gw.utils.utils import get_args
from bim_gw.datasets.simple_shapes.data_modules import add_domains_to_registry as add_simple_shapes_domains_to_registry
from bim_gw.modules.gw import GlobalWorkspace

args = get_args()
# get_domains only require img_size if the AttributeModule is loaded. Otherwise, it can be omitted.

# Typically, necessary domains are added to the domain registry when loading the data module class.
# As we are skipping this step for now, we will need to load the registry manually. Here, we load the necessary modules
# for the simple_shapes dataset.
add_simple_shapes_domains_to_registry()  # After this, we can call get_domains without issue when using the unimodal modules loaded by the simple shapes dataset.
domain_mods = get_domains(args, args.img_size)  # load the required modules
global_workspace = GlobalWorkspace.load_from_checkpoint(args.checkpoint, domain_mods=domain_mods, strict=False)
```

You can retrieve the different domain models:
```python
visual_model = global_workspace.domain_mods['v']
text_model = global_workspace.domain_mods['t']
attr_model = global_workspace.domain_mods['attr']
```
The available ones correspond to the one selected in the `global_workspace.selected_domains` configuration value.
In the following, we will assume we have `global_workspace.selected_domains = ['v', 't']`

Now assuming you have some domain data in the form:
```python
domains = {
    "v": visual_data,  # we will see how to get data from the dataset in the next chapter.
    "t": text_data
}
```

### Encode unimodal data

You can first get the unimodal latent representation using the following:
```python
visual_latent = visual_model.encode(domains['v'])
```
Or use the helper function to do this automatically for all domains:

```python
latent_domains = global_workspace.encode_uni_modal(domains)
visual_latent = latent_domains['v']
```

Note: to use the global workspace, prefer the helper over the `domain_mod.encode()` method to avoid shape issues.

### Get multimodal representations
To get the multimodal latent representation from one domain, use the following:
```python
visual_multimodal_latent = global_workspace.project(latent_domains, keep_domains=['v'])
text_multimodal_latent = global_workspace.project(latent_domains, keep_domains=['t'])
averaged_multimodal_latent = global_workspace.project(latent_domains)
```
If `keep_domains` is omitted, the GW representation will be the sum of the projection of all domains.

### Get unimodal representations from the GW
```python
predicted_latents = global_workspace.adapt(global_workspace.predict(visual_multimodal_latent))
predicted_text_latent = predicted_latents['t']
```
Note that `global_workspace.adapt` is required if we want to obtain prediction in the same form as the input. Otherwise, it is a form fit for the domain loss functions.

### Get back domain data
You can use the `domain_mod.decode()` method
```python
text_description, _, _ = text_model.decode(predicted_text_latent)
```

## Summary of the functions
![Architecture of the model](https://github.com/bdvllrs/bimGW/blob/526d93e52b36ca1076690e56ddc395e0342a33d3/images/architecture.png)

## Up next
The following chapters are for people who want to understand the code or contribute to the project.

[← Configuration](https://github.com/bdvllrs/bimGW/wiki/Configuration) | [Dataset →](https://github.com/bdvllrs/bimGW/wiki/Dataset)