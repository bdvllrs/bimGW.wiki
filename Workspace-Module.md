Workspace Module specialist inherit from the `bim_gw.modules.workspace_module.WorkspaceModule` class.

They must implement the methods:
* `encode(self, x)`: encode the input domain into a latent representation (vector form)
* `decode(self, z)`: decode te latent representation into the domain space.

Each domain can have one or several vectors to optimize.

They have have the following attributes:
* `output_dims: list` a list of dimension for all vectors to optimize.
* `decoder_activation_fn: list` a list of activation function for all vectors.