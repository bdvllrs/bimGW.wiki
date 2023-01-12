## Creating the dataset
The dataset is generated using the `scripts/create_shape_dataset.py` script.
It generates a training, validation and testing set of 3 different domains: visual (v), attributes (attr), and text (t).

Here are some visual examples:

![Dataset visual examples](https://github.com/bdvllrs/bimGW/blob/d24a9c3bab2cac8b8ad724710714b8ec06223e06/images/shapes_dataset.png)

## Configuration
You can configure the generation of the dataset from the config. Here are the relevant configuration entries:

* `seed` seeds the generation of the dataset.
* `img_size` width and height of the images.
* `simple_shapes_path` where to save the dataset. See below for the structure of the generated dataset.
* `fetchers.t.bert_latents` where to save the BERT features of the text domain. Is be a `.npy` file.

## Generated dataset
The dataset is created in the location given by `simple_shapes_path`.

It generates:
* 1 000 000 training samples: Only the first 500 000 are actually used during training. The other 500 000 were created if we wanted to separate the data used for the unmatched and matched examples, which was not done in the end.
* 50 000 val and 50 000 text examples.


It generates different files and folders:
* `train`, `val` and `test` folders with the different images;
* the attributes in the files `$split_labels.npy` with `$split` in `['train', 'val', 'test']`;
* the text captions in the files `$split_captions.npy`;
* the text caption choices in the `$split_caption_choices.npy` (choices used to create the text structure using the [text generator](https://github.com/bdvllrs/attributes-to-language));
* the BERT features in the files `$split_${fetchers.t.bert_latents}`;

## Dataset classes



## Up next
[← Using trained models](https://github.com/bdvllrs/bimGW/wiki/Using-trained-models) | [Unimodal modules →](https://github.com/bdvllrs/bimGW/wiki/Workspace-Module)