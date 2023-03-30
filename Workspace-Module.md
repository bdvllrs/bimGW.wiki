Workspace Module specialist inherits from the `bim_gw.modules.domain_modules.DomainModule` class.

They are unimodal modules that can encode an input in its domain into (a) latent vector(s) and recreate an output of the domain given the latent vector(s).

![Architecture of the model](https://github.com/bdvllrs/bimGW/blob/d6ea01b805f3b3b053e7132fda27acf754965121/images/architecture.png)

## Domain specification
A WorkspaceModule must provide to the `super.__init__` a `DomainSpec` object with the following information:

```python
from bim_gw.modules.domain_modules.domain_module import DomainModule, DomainSpecs
from bim_gw.modules.workspace_encoders import DomainDecoder, DomainEncoder

class DomainModule(DomainModule):

   def __init__(self):
        super().__init__(          
            DomainSpecs(
                # Mandatory values
                input_keys=["img"],  # the list of all input keys of the related DomainItems
                latent_keys=["z_img"],  # the list of all latent keys that this module will produce.
                # A dict mapping the latent keys to their dimensions.
                output_dims={"z_img": 12},
                decoder_activation_fn={"z_img": None},  # A dict mapping the latent keys with its activation function
                losses={"z_img": F.mse_loss},  # a dict mapping the latent keys to its loss function

                # Optional values
                workspace_encoder_cls=DomainEncoder  # Class to encode the unimodal latent representations to the GW. Defaults to DomainEncoder
                workspace_decoder_cls=DomainDecoder  # Class to decode the GW to the unimodal latent representations. Defaults to DomainDecoder
            )
        )
        
        # You can then access the spec via:
        specs = self.domain_specs
```


## Methods to implement
It must implement the methods:
* `WorkspaceModule.encode(x)`: encode the input domain into a latent representation (vector form). Returns or a list of PyTorch tensors. The list is required as the latent space can be separated to have different activation functions and loss functions. For example, for the attribute domain of simple shapes, one item is the classification of the shapes, and another is the regression of the attributes.
* `WorkspaceModule.decode(z)`: decode the latent representation into the domain space. Takes in a list of latent vectors.
* `WorkspaceModule.log_domain(logger, x, name, max_examples=None, step=None)` logic to log domain data to a logger (wandb, tensorboard, ...). `logger` is a PytorchLigthning logger (wandb, tensorboard, ...); `x` is the **raw** domain data (as after a `.decode()`); `name` is the log_name; `max_examples` is the number of examples to log; `step` is the step value for the logger.

Optional implementation
* `WorkspaceModule.adapt(z)`: adapt the output of the model through the GW. This can negate some effects due to the "decoder_activation_fn". By default, does nothing.
* `WorkspaceModule.log_domain_from_latent(logger, z, name, max_examples=None, step=None)` logic to log domain from the latent representation. By default, calls `WorkspaceModule.log_domain(logger, WorkspaceModule.decode(z), name, max_examples, step)`.

## When is `WorkspaceModule.adapt(z)` useful?
A typical example is when using classification, you might want to use a cross-entropy loss.
Here is a module example
```python
from torch.nn import functional as F

def nll_loss(x, y):
    y = torch.argmax(y, 1)  # the inputs and targets are always the same format, so is a one-hot vector
    return F.nll_loss(x, y)


class ClassificationModule(DomainModule):
    def __init__(self, num_classes):
        super().__init__(          
            DomainSpecs(
                # One classification with num_classes defines the output dimensions
                input_keys=["cls"],
                latent_keys=["one_hot"], 
                output_dims={"one_hot": num_classes},
                # Apply a softmax to prepare for the Negative Log-Likelihood loss
                decoder_activation_fn={"one_hot": torch.nn.LogSoftmax(dim=1)},  
                # This means that after translation from the GW, a log-softmax function will be applied.
                # Note that this is not the same format as the latent representation coming from encode.
                # We will need to change this with self.adapt.
                losses={"one_hot": nll_loss},  
                # We will use the default encoder and decoders, so there is no need to specify `self.workspace_encoder_cls` and `self.workspace_decoder_cls`.
            )
        )

        self.num_classes = num_classes

    def encode(self, x):
        # we assume x is an integer representing the class
        # we need to transform it into a one-hot vector
        # we need to return a list of vector, so we just put the one-hot in a list.
        return {"one_hot": F.one_hot(x['cls'], self.num_classes).type_as(torch.float32)}

    def adapt(self, z):
        # now the input is a log-softmax. We want a one-hot vector (or close to one)
        # We simply need to use the exponential!
        return {"one_hot": z["one_hot"].exp()}  # we get a list with only one element corresponding to the output of self.encode
   
    def decode(self, z):
        # Now, we want to go back to the integer class
        return {"cls": torch.argmax(z["one_hot"], dim=-1)}  # we get a list with only one element corresponding to the output of self.encode

    def log_domain(self, logger, x, name, max_examples=None, step=None):
        # here is the logic to log to wandb (for example)
        # here, we will just log the class as a text
        if logger is not None:
            classes = x["cls"][:max_examples].unsqueeze(1).tolist()
            logger.log_table(name, columns=['class'], data=classes, step=step)
```

## Accuracy
To compute an accuracy on the classification part of the model, the attribute `DomainSpecs.requires_acc_computation` must be set to True, and the method `compute_acc(self, acc_metric, predictions, targets)` implemented.
* `acc_metric`: the accuracy metric over steps or epochs. `acc_metric(pred, target)` 
* `predictions`: output of the `self.decode` method.
* `targets`: output of the dataloader for this domain.
The method must return `acc_metric(pred, target)`.

## How to add a new WorkspaceModule?
If you want to make your module available, first decide on a name to use in the configuration value `global_workspace.selected_domains` (here, we will use "`cls`"). This function should load a pre-trained checkpoint. You may need to add configuration values (for example, `global_workspace.cls_checkpoint`).

Then you need to add your module to the module registry.

```python
from bim_gw.utils import registries

domain_name = "cls"

@registries.register_domain(domain_name)
def load_cls_domain_callback(args, img_size=None):
    return ClassificationModule.load_from_checkpoint(args.global_workspace.cls_checkpoint)

# You can later access one domain with `registries.get_domain(domain_name)`
```

Or similarly, to add without a decorator:

```python
from bim_gw.utils import registries

add_domain_to_registry("cls", lambda args, img_size=None: ClassificationModule.load_from_checkpoint(args.global_workspace.cls_checkpoint))
```

That's it! Now the `get_domains` helper function will be able to load your domain module.

Note: Adding the module to the registry must be done before calling `get_domains`.

Note 2: A good location to add domains to the register is when you initialize the data module class.

Note 3: If a domain_name already exists in the register, the new one will **not** be added.

## Faster training with `pre_saved_latents`
If loading the raw data or the `encode` and `decode` methods are slow, you may want to save already encoded versions of the module.

In the configuration, add the path name for the module in the `global_workspace.load_pre_saved_lantents` configuration value, and set `global_workspace.use_pre_saved = true`.

For example, you might already want it for the visual module:
```yaml
...
global_workspace:
  ...
  use_pre_saved: true
  load_pre_saved_latents: 
    v: "name_of_file.npy"  # this does not exist yet
  ...
```
To create the file, then use the script `scripts/save_unimodal_latents.py`. It will use the checkpoint that `get_domains` is loading (for visual, the `global_workspace.vae_checkpoint` configuration value).

That's it! Next time you run `scripts/train.py`, it will use the pre_saved_latents instead of the original module's methods.

_Remark_. For the language domain, the raw data has already been transformed into BERT sequences (at the `domain_loader.t.bert_latents` location), so there is no need to add pre-saved latent vectors for the BERT features.

## Up next
[← Dataset](https://github.com/bdvllrs/bimGW/wiki/Dataset) | [Global Workspace Module →](https://github.com/bdvllrs/bimGW/wiki/Global-Workspace-Module)