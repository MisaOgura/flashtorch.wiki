# Saliency maps

**[Saliency](https://en.wikipedia.org/wiki/Salience_(neuroscience))** in human visual perception is a _subjective quality_ that makes certain things within the field of view _stand out_ from the rest and _grabs our attention_.

**Saliency maps** in computer vision provide indications of the most salient regions within images. By creating a saliency map for neural networks, we can gain some intuition on _"where the network is paying the most attention to"_ in an imput image.

## Example notebooks

- [Image-specific class saliency map with backpropagation](https://github.com/MisaOgura/flashtorch/blob/master/examples/visualise_saliency_with_backprop.ipynb)
- [Google Colab version](https://colab.research.google.com/github/MisaOgura/flashtorch/blob/master/examples/visualize_saliency_with_backprop_colab.ipynb): best for playing around)

## AlexNet visualizaion

Using `flashtorch.saliency` module, let's visualize image-specific class saliency maps of [AlexNet](https://arxiv.org/abs/1404.5997) pre-trained on [ImageNet](http://www.image-net.org/) classification tasks.

**Great gray owl** (class index 24):
The network is focusing on the sunken eyes and the round head for this owl.

![Saliency map of great grey owl in Alexnet](https://github.com/MisaOgura/flashtorch/blob/master/examples/images/alexnet_great_grey_owl.png)

**Peacock** (class index 84):
But it doesn't always focus on the eyes and head of an animal. In its world's view, what makes peacock a peacock is the eyespots on its tail!

![Saliency map of peacock in Alexnet](https://github.com/MisaOgura/flashtorch/blob/master/examples/images/alexnet_peacock.png)

**Toucan** (class index 96):
And in case of a toucan, the network is paying an intense attention on its beak.

![Saliency map of toucan in Alexnet](https://github.com/MisaOgura/flashtorch/blob/master/examples/images/alexnet_tucan.png)

Do you agree?

## Insights on transfer learning

In the example above, we've visualized saliency maps for a network that has been trained on ImageNet and used images of objects which it _already knows_.

We can take a step further and investigate _how the network's perception changes_ before and after the training, when presented by a new object.

This time, I'm going to use [DenseNet](https://arxiv.org/abs/1608.06993), which is again pre-trained on ImageNet (1000 classes), and train it into a flower classifier to recognize 102 species of flowers ([dataset](http://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html)).

With _no additional training_, and just by swapping out the last fully-connected layer, the model performs very poorly (0.1% test accuracy). By plotting the gradients, we can see that the network is mainly focusing on the shape of the flower.

**Foxgloves** as an example:

![Transfer learning pre](https://github.com/MisaOgura/flashtorch/blob/master/examples/images/transfer_learning_pre.png)

With training, the model now achieves 98.7% test accuracy. But _why_? What is it that it's seeing now, that it wasn't before?

The network has _learnt to shift its focus_ on the mottled patten within flower cups! In its world's view, that is the most distinguishing things about this object, which I think closely align with what _we_ deem the most unique trait of this flower.

![Transfer learning post](https://github.com/MisaOgura/flashtorch/blob/master/examples/images/transfer_learning_post.png)