## Quick install (for use only)
Install the project from git:
```bash
pip install git+https://github.com/bdvllrs/bimGW.git
```

This will:
* allow you to use pre-trained models.

This will **NOT**:
* allow you to fine-tune models;
* allow you to tinker with the project.


## Contributing to the project
Download the git repository
```bash
git clone git@github.com:bdvllrs/bimGW.git & cd bimGW
```

Install the project in "editable" mode so you can still edit files.
Before doing this, you probably want to create a new virtual environment for the project.
```bash
pip install -e ".[all]"
```

Note: `[all]` allows downloading the wandb dependency for experiment logging.

## Up next
[Project Architecture →](https://github.com/bdvllrs/bimGW/wiki/Project-Architecture)