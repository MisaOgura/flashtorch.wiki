A proper API guide is under construction!

For now, below are available modules.

- `flashtorch.utils`: some useful utilility functions for data handling & transformation
  - [Available functions](#flashtorchutils)
- `flashtorch.utils.imagenet`: `ImageNetIndex` class for easy-ish retrieval of class index
  - [Class docstring](#flashtorchutilsimagenet)
- `flashtorch.saliency.backprop`: `Backprop` class for calculating gradients
  - [Class docstring](#flashtorchsaliencybackprop)

You can inspect available functions within each module with built-in Python
function `help`.

### `flashtorch.utils`

```terminal
>>> import flashtorch
>>> help(flashtorch.utils)
Help on package flashtorch.utils in flashtorch:

NAME
    flashtorch.utils - flashtorch.utils

DESCRIPTION
    This module provides utility functions for image handling and tensor
    transformation.

PACKAGE CONTENTS
    imagenet
    resources (package)

FUNCTIONS
    apply_transforms(image, size=224)
        Transforms a PIL image to torch.Tensor.

        Applies a series of tranformations on PIL image including a conversion
        to a tensor. The returned tensor has a shape of :math:`(N, C, H, W)` and
        is ready to be used as an input to neural networks.

        First the image is resized to 256, then cropped to 224. The `means` and
        `stds` for normalisation are taken from numbers used in ImageNet, as
        currently developing the package for visualizing pre-trained models.

        The plan is to to expand this to handle custom size/mean/std.

        Args:
            image (PIL.Image.Image or numpy array)
            size (int, optional, default=224): Desired size (width/height) of the
                output tensor

        Shape:
            Input: :math:`(C, H, W)` for numpy array
            Output: :math:`(N, C, H, W)`

        Returns:
            torch.Tensor (torch.float32): Transformed image tensor

        Note:
            Symbols used to describe dimensions:
                - N: number of images in a batch
                - C: number of channels
                - H: height of the image
                - W: width of the image

    denormalize(tensor)
        Reverses the normalisation on a tensor.

        Performs a reverse operation on a tensor, so the pixel value range is
        between 0 and 1. Useful for when plotting a tensor into an image.

        Normalisation: (image - mean) / std
        Denormalisation: image * std + mean

        Args:
            tensor (torch.Tensor, dtype=torch.float32): Normalized image tensor

        Shape:
            Input: :math:`(N, C, H, W)`
            Output: :math:`(N, C, H, W)` (same shape as input)

        Return:
            torch.Tensor (torch.float32): Demornalised image tensor with pixel
                values between [0, 1]

        Note:
            Symbols used to describe dimensions:
                - N: number of images in a batch
                - C: number of channels
                - H: height of the image
                - W: width of the image

    format_for_plotting(tensor)
        Formats the shape of tensor for plotting.

        Tensors typically have a shape of :math:`(N, C, H, W)` or :math:`(C, H, W)`
        which is not suitable for plotting as images. This function formats an
        input tensor :math:`(H, W, C)` for RGB and :math:`(H, W)` for mono-channel
        data.

        Args:
            tensor (torch.Tensor, torch.float32): Image tensor

        Shape:
            Input: :math:`(N, C, H, W)` or :math:`(C, H, W)`
            Output: :math:`(H, W, C)` or :math:`(H, W)`, respectively

        Return:
            torch.Tensor (torch.float32): Formatted image tensor (detached)

        Note:
            Symbols used to describe dimensions:
                - N: number of images in a batch
                - C: number of channels
                - H: height of the image
                - W: width of the image

    load_image(image_path)
        Loads image as a PIL RGB image.

        Args:
            image_path (str): A path to the image

        Returns:
            An instance of PIL.Image.Image in RGB

    standardize_and_clip(tensor, min_value=0.0, max_value=1.0)
        Standardizes and clips input tensor.

        Standardize the input tensor (mean = 0.0, std = 1.0), ensures std is 0.1
        and clips it to values between min/max (default: 0.0/1.0).

        Args:
            tensor (torch.Tensor):
            min_value (float, optional, default=0.0)
            max_value (float, optional, default=1.0)

        Shape:
            Input: :math:`(C, H, W)`
            Output: Same as the input

        Return:
            torch.Tensor (torch.float32): Normalised tensor with values between
                [min_value, max_value]

    visualize(input_, gradients, max_gradients, cmap='viridis', alpha=0.5)

FILE
    /Users/misao/Projects/personal/flashtorch/flashtorch/utils/__init__.py


>>> help('flashtorch.saliency')
Help on package flashtorch.saliency in flashtorch:

NAME
    flashtorch.saliency

PACKAGE CONTENTS
    backprop

FILE
    /Users/misao/Projects/personal/flashtorch/flashtorch/saliency/__init__.py
```

### `flashtorch.utils.imagenet`

```terminal
>>> import flashtorch
>>> help(flashtorch.utils.imagenet)
Help on module flashtorch.utils.imagenet in flashtorch.utils:

NAME
    flashtorch.utils.imagenet - # -*- coding: utf-8 -*-

CLASSES
    collections.abc.Mapping(collections.abc.Collection)
        ImageNetIndex

    class ImageNetIndex(collections.abc.Mapping)
     |  Interface to retrieve ImageNet class indeces from class names.
     |
     |  This class implements a dictionary like object, aiming to provide an
     |  easy-to-use look-up table for finding a target class index from an ImageNet
     |  class name.
     |
     |  Reference:
     |      - ImageNet class index: https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json
     |      - Synsets: http://image-net.org/challenges/LSVRC/2015/browse-synsets
     |
     |  Note:
     |      Class names in `imagenet_class_index.json` has been slightly modified
     |      from the source due to duplicated class names (e.g. crane). This helps
     |      make the use of this tool simpler.
     |
     |  Method resolution order:
     |      ImageNetIndex
     |      collections.abc.Mapping
     |      collections.abc.Collection
     |      collections.abc.Sized
     |      collections.abc.Iterable
     |      collections.abc.Container
     |      builtins.object
     |
     |  Methods defined here:
     |
     |  __contains__(self, key)
     |
     |  __getitem__(self, phrase)
     |
     |  __init__(self)
     |      Initialize self.  See help(type(self)) for accurate signature.
     |
     |  __iter__(self)
     |
     |  __len__(self)
     |
     |  items(self)
     |      D.items() -> a set-like object providing a view on D's items
     |
     |  keys(self)
     |      D.keys() -> a set-like object providing a view on D's keys
     |
     |  ----------------------------------------------------------------------
     |  Data descriptors defined here:
     |
     |  __dict__
     |      dictionary for instance variables (if defined)
     |
     |  __weakref__
     |      list of weak references to the object (if defined)
     |
     |  ----------------------------------------------------------------------
     |  Data and other attributes defined here:
     |
     |  __abstractmethods__ = frozenset()
     |
     |  ----------------------------------------------------------------------
     |  Methods inherited from collections.abc.Mapping:
     |
     |  __eq__(self, other)
     |      Return self==value.
     |
     |  get(self, key, default=None)
     |      D.get(k[,d]) -> D[k] if k in D, else d.  d defaults to None.
     |
     |  values(self)
     |      D.values() -> an object providing a view on D's values
     |
     |  ----------------------------------------------------------------------
     |  Data and other attributes inherited from collections.abc.Mapping:
     |
     |  __hash__ = None
     |
     |  __reversed__ = None
     |
     |  ----------------------------------------------------------------------
     |  Class methods inherited from collections.abc.Collection:
     |
     |  __subclasshook__(C) from abc.ABCMeta
     |      Abstract classes can override this to customize issubclass().
     |
     |      This is invoked early on by abc.ABCMeta.__subclasscheck__().
     |      It should return True, False or NotImplemented.  If it returns
     |      NotImplemented, the normal algorithm is used.  Otherwise, it
     |      overrides the normal algorithm (and the outcome is cached).

FILE
    /Users/misao/Projects/personal/flashtorch/flashtorch/utils/imagenet.py
```

### `flashtorch.saliency.backprop`

```terminal
>>> import flashtorch
>>> help(flashtorch.saliency.backprop)
Help on module flashtorch.saliency.backprop in flashtorch.saliency:

NAME
    flashtorch.saliency.backprop

CLASSES
    builtins.object
        Backprop

    class Backprop(builtins.object)
     |  Provides an interface to perform backpropagation.
     |
     |  This class provids a way to calculate the gradients of a target class
     |  output w.r.t. an input image, by performing a single backprobagation.
     |
     |  The gradients obtained can be used to visualise an image-specific class
     |  saliency map, which can gives some intuition on regions within the input
     |  image that contribute the most (and least) to the corresponding output.
     |
     |  More details on saliency maps: `Deep Inside Convolutional Networks:
     |  Visualising Image Classification Models and Saliency Maps
     |  <https://arxiv.org/pdf/1312.6034.pdf>`_.
     |
     |  Args:
     |      model: A neural network model from `torchvision.models
     |          <https://pytorch.org/docs/stable/torchvision/models.html>`
     |
     |  Methods defined here:
     |
     |  __init__(self, model)
     |      Initialize self.  See help(type(self)) for accurate signature.
     |
     |  calculate_gradients(self, input_, target_class=None, take_max=False, guided=False, use_gpu=False)
     |      Calculates gradients of the target_class output w.r.t. an input_.
     |
     |      The gradients is calculated for each colour channel. Then, the maximum
     |      gradients across colour channels is returned.
     |
     |      Args:
     |          input_ (torch.Tensor): With shape :math:`(N, C, H, W)`.
     |          target_class (int, optional, default=None)
     |          take_max (bool, optional, default=False): If True, take the maximum
     |              gradients across colour channels for each pixel.
     |          guided (bool, optional, default=Fakse): If True, perform guided
     |              backpropagation. See `Striving for Simplicity: The All
     |              Convolutional Net <https://arxiv.org/pdf/1412.6806.pdf>`_.
     |          use_gpu (bool, optional, default=False): Use GPU if set to True and
     |              `torch.cuda.is_available()`.
     |
     |      Returns:
     |          gradients (torch.Tensor): With shape :math:`(C, H, W)`.
     |
     |  ----------------------------------------------------------------------
     |  Data descriptors defined here:
     |
     |  __dict__
     |      dictionary for instance variables (if defined)
     |
     |  __weakref__
     |      list of weak references to the object (if defined)

FILE
    /Users/misao/Projects/personal/flashtorch/flashtorch/saliency/backprop.py
```