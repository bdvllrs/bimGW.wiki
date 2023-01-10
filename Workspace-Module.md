# Workspace Modules

Workspace Module specialist inherit from the `bim_gw.modules.workspace_module.WorkspaceModule` class.

They are unimodal modules which can encode an input in its domain into (a) latent vector(s), and recreate an output of the domain given the latent vector(s).

![Architecture of the model](https://github.com/bdvllrs/bimGW/blob/d24a9c3bab2cac8b8ad724710714b8ec06223e06/images/architecture.png)

## Methods to implement
It must implement the methods:
* `encode(self, x)`: encode the input domain into a latent representation (vector form). Returns either one pytorch tensor, or a list of pytorch tensors.
* `decode(self, z)`: decode te latent representation into the domain space. Takes in a vector or a list of latent vectors, depending on what the encode method returns.

## Attributes
It must have the following attributes:
* `output_dims: list` a list of dimension for all the latent vectors. For example, if your latent representation contains a vector of dimension 2, and one of dim 3, `self.output_dims = [2, 3]`.
* `decoder_activation_fn: list` a list of activation function for the corresponding latent vectors.

## Accuracy
To compute an accuracy on classication part of the model, the attribute `self.requires_acc_computation` must be set to True and the method `compute_acc(self, acc_metric, predictions, targets)` implemented.
* `acc_metric`: the accuracy metric over steps or epochs. `acc_metric(pred, target)` 
* `predictions`: output of the `self.decode` method.
* `targets`: output of the dataloader for this domain.
The method must return `acc_metric(pred, target)`.


# Up next
[← Unimodal modules](https://github.com/bdvllrs/bimGW/wiki/Workspace-Module) | [Global Workspace Module →](https://github.com/bdvllrs/bimGW/wiki/Global-Workspace-Module)