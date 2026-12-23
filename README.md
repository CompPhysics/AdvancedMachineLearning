# Advanced Machine Learning and Data Analysis for the Physical Sciences

This repository contains information about the course FYS5429/9429,
Advanced Machine Learning and Data Analysis for the Physical Sciences,
spanning from weekly plans to lecture material and various reading
assignments.  The emphasis is on deep learning algorithms, starting
with the mathematics of neural networks (NNs) and of deep learning.
New in 2027 is a stronger focus on the solution of differential
equations with neural networks, in particular physics-informed neural
networks (PINNs) and their extensions, which occupy the first weeks of
the semester.  We move then on to recurrent NNs (RNNs), convolutional
NNs (CNNs), autoencoders and transformers, to finally discuss
generative methods. These include Boltzmann machines and energy-based
models, variational autoencoders, diffusion models and normalizing
flows. Generative adversarial networks are not lectured in spring 2027.

The schedule is adaptive. The lecture plan for the spring 2027 (see
below) builds on the plan from the spring 2026, with more time for
differential equations and with recurrent networks before
convolutional ones. The course can also be used as a self-study course
and besides the lectures, many of you may wish to independently work
on your own projects related to for example your thesis or research.

![alt text](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/images/image001.jpg?raw=true)

### Lecture notes in PDF format, as a Jupyter-book, programs, and weekly material
- [Lecture notes in PDF format](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf) (Machine Learning and the Physical Sciences; chapters 8-17 cover the topics of this course. The same lecture notes are used in the courses FYS-STK3155/4155 and FYS4425/9425)
- [Lecture notes as Jupyter-book](https://educationalmaterialuio.github.io/MachineLearningUiO/doc/LectureNotes/_build/html/intro.html) (notebooks for each chapter)
- [Programs for each chapter of the lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/tree/main/doc/BookML/BookPrograms)
- [Weekly material](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial) (slides in PDF format, the LaTeX source of the slides with its figures, Jupyter notebook and programs for each week), see also schedule below

### Other textbooks used:
- Goodfellow, Bengio and Courville, Deep Learning, see https://www.deeplearningbook.org/
- Sebastian Raschka, Yuxi Liu and Vahid Mirjalili, Machine Learning with PyTorch and Scikit-Learn, see https://www.packtpub.com/product/machine-learning-with-pytorch-and-scikit-learn/9781801819312 and https://sebastianraschka.com/blog/2022/ml-pytorch-book.html
- David Foster, Generative Deep Learning, see https://www.oreilly.com/library/view/generative-deep-learning/9781098134174/
- Babcock and Bali, Generative AI with Python and TensorFlow 2, see https://github.com/PacktPublishing/Hands-On-Generative-AI-with-Python-and-TensorFlow-2
- Berner, Grohs, Kutyniok and Petersen, The Modern Mathematics of Deep Learning, see https://arxiv.org/abs/2105.04026

### Time: Lab and exercise sessions each Friday at 815am-10am CET and lectures Fridays at 215pm-4pm CET (The lecture sessions will be recorded)
- Lab and exercise sessions in room FØ434 and lectures in Kristian Birkelands auditorium, both in the Physics building, Department of Physics
- Permanent Zoom link for the whole semester is https://uio.zoom.us/my/mortenhj

## Practicalities

- We plan to work on two projects which will define the content of the course, the format can be agreed upon by the participants
- No exam, only two projects. Each project counts 50% of the final grade. Alternatively one long project which counts 100% of the final grade
- For project proposals, see the [project folder](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/Projects). The lab and exercise sessions are largely devoted to work on the projects
- For the use of large language models in the projects, see the [LLM usage declaration guidelines](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/LLM_Usage_Declaration_Guidelines.md)
- All info at the GitHub address https://github.com/CompPhysics/AdvancedMachineLearning

## Deep learning methods covered (tentative plan)

### Deep learning, classics
- Feed forward neural networks (NNs) and the mathematics of deep learning
- Neural networks for differential equations: physics-informed neural networks (PINNs) and their extensions (error estimates, Fourier features, the deep Ritz method, high-dimensional equations, operator learning)
- Recurrent neural networks (RNNs)
- Convolutional neural networks (CNNs)
- Autoencoders and principal component analysis
- Transformers
- Graph neural networks (not lectured in spring 2027, see chapter 14 of the lecture notes)

### Deep learning, generative methods
- Basics of generative models
- Boltzmann machines and energy-based methods
- Variational autoencoders (VAEs)
- Diffusion models
- Normalizing flows
- Generative adversarial networks (GANs) (not lectured in spring 2027, see chapter 18 of the lecture notes)

### Reinforcement learning and AI agents for science
- These topics are not covered here. They are the topics of the course FYS4425/9425, Reinforcement Learning and AI Agents for the Physical Sciences, which follows chapters 19-23 of the lecture notes
- For AI agents for science, these lectures are excellent, see https://agents4science.github.io/Class/curriculum.html
- For reinforcement learning, see Sutton and Barto, Reinforcement Learning: An Introduction, https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf

## Week 1, Friday January 22, 2027. Presentation of the Course, and the Mathematics of Deep Learning
  - Presentation of the course, overview and discussion of possible projects
  - Reminder on the basic ingredients of machine learning, and why neural networks in the physical sciences
  - Mathematics of deep learning, part I: the universal approximation theorem, width, depth and the curse of dimensionality
  - The three errors of a trained network (approximation, optimization, generalization), the double descent and the implicit bias of gradient descent
  - The equations of a neural network: notation, the feed-forward pass and the cost function
  - Lab/exercise session: getting started, project ideas
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week1/week1.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week1/week1.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week1/week1.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week1)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 8, sections 8.1-8.5, 8.7 and 8.15.1-8.15.2. See also Goodfellow et al chapters 6 and 7, Raschka et al chapter 11, and Berner et al, The Modern Mathematics of Deep Learning, sections 1.1 and 1.2

## Week 2, Friday January 29, 2027. Backpropagation, Why Gradient Descent Works, and the First Differential Equations
  - Backpropagation: the four equations, the algorithm and its cost, and writing a neural network code
  - Activation functions, vanishing gradients, initialization, batch normalization, dropout and the hyperparameters
  - Mathematics of deep learning, part II: the neural tangent kernel, lazy training and the spectral bias
  - The first differential equations solved with a neural network: trial solutions, the residual as cost function and derivatives with respect to the input
  - Lab/exercise session: presentations of project proposals
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week2/week2.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week2/week2.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week2/week2.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week2)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 8, sections 8.6, 8.8-8.10, 8.12 and 8.15.3-8.15.4, and chapter 9, sections 9.1-9.5. See also Goodfellow et al chapters 6 and 7 and Raschka et al chapter 11. For PyTorch see Raschka et al chapter 12

## Week 3, Friday February 5, 2027. Partial Differential Equations and Physics-Informed Neural Networks
  - Partial differential equations with neural networks: the diffusion and the wave equations with trial solutions
  - Physics-informed neural networks (PINNs): the conditions as soft constraints and the weights of the composite cost function
  - PINNs for other equations: the diffusion equation in two, three and five space dimensions, the Poisson equation on a square and on an annulus, and the non-linear Burgers equation
  - Inverse problems: recovering parameters of an equation from data
  - What can be proved about a PINN: stability, a-posteriori error bounds and the role of the collocation points
  - Lab/exercise session: groups and topics for the first project, and the notebook of week 2
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week3/week3.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week3/week3.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week3/week3.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week3)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 9, sections 9.6-9.10, 9.12 and 9.14. See also Raissi, Perdikaris and Karniadakis, Journal of Computational Physics 378, 686 (2019), and Karniadakis et al, Nature Reviews Physics 3, 422 (2021)

## Week 4, Friday February 12, 2027. Black-Scholes, Operator Learning, Links to Generative Models and the Road to Recurrent Neural Networks
  - The Black-Scholes equation as a PINN with non-trivial conditions, and the role of the scale of the variables
  - Extensions of the basic PINN: Fourier features, the deep Ritz method and high-dimensional equations with the Feynman-Kac formula
  - Operator learning: the solution operator, principal components as a baseline, DeepONet and the Fourier neural operator, and how to test a learned operator
  - From one solution to a distribution of solutions: when to use a generative model, Bayesian inverse problems, and diffusion models as differential equations
  - Motivation for recurrent neural networks: time stepping as a recurrence, and the damped oscillator
  - Lab/exercise session: the plan for the first project, and the notebook of week 3
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week4/week4.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week4/week4.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week4/week4.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week4)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 9, sections 9.11, 9.13, 9.15 and 9.16. See also Lu et al, Nature Machine Intelligence 3, 218 (2021), Kovachki et al, Journal of Machine Learning Research 24 (89), 1 (2023), and Song et al, Score-based generative modeling through stochastic differential equations, ICLR (2021)

## Week 5, Friday February 19, 2027. Recurrent Neural Networks: Sequences, States and Backpropagation through Time
  - Sequences and states: what we want from a sequence model, and the simple recurrent neural network (RNN)
  - The recurrence as the time step of a differential equation, continued from week 4
  - The network as a dynamical system: memory kernels, fixed points, contraction and fading memory
  - Backpropagation through time: the recursion of week 2 along the time axis, sums of outer products and sums over paths
  - Backpropagation through time as the discrete adjoint method, and the recovery of a parameter of the equation
  - Lab/exercise session: first results of project 1, and the notebook of week 4
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week5/week5.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week5/week5.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week5/week5.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week5)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 11, sections 11.1-11.4 and 11.9.1-11.9.3. See also Goodfellow et al chapter 10 and Raschka et al chapter 15

## Week 6, Friday February 26, 2027. Recurrent Neural Networks in Practice: Long Sequences, Long Short-Term Memory and Baselines
  - Why long sequences are hard: vanishing and exploding gradients, the memory horizon, gradient clipping and truncated backpropagation through time
  - Long short-term memory (LSTM) and gated recurrent units (GRU), in equations and in code, and the adding problem as a task that needs memory
  - Forecasting with baselines: one step ahead against a free run, linear recurrences and random networks with a fitted readout
  - Learning the step or learning the vector field: the integrator inside the model, and stacked recurrent layers
  - Lab/exercise session: project 1, and the notebook of week 5
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week6/week6.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week6/week6.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week6/week6.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week6)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 11, sections 11.5-11.9. See also Goodfellow et al chapter 10, Raschka et al chapter 15, Hochreiter and Schmidhuber, Neural Computation 9, 1735 (1997), and Pascanu et al, On the difficulty of training recurrent neural networks, ICML (2013)

## Week 7, Friday March 5, 2027. Mathematics of Convolutional Neural Networks
  - Why convolution: counting parameters, locality and parameter sharing; from shared weights in time (recurrent networks) to shared weights in space
  - Convolution as a structured matrix: polynomial multiplication, Toeplitz and circulant matrices, the convolution theorem and filters as frequency responses, padding and cross-correlation
  - The convolutional layer: channels, stride and padding, output sizes and parameter counts; equivariance and the theorem that singles out convolution; pooling and the receptive field
  - Backpropagation through convolution and pooling: the backward pass as the adjoint, and the transposed convolution
  - Lab/exercise session: project 1, and the notebook of week 6
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week7/week7.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week7/week7.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week7/week7.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week7)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 10, sections 10.1-10.8. See also Goodfellow et al chapter 9, Raschka et al chapter 14, and Dumoulin and Visin, A guide to convolution arithmetic for deep learning, arXiv:1603.07285

## Week 8, Friday March 12, 2027. Convolutional Neural Networks with Codes
  - Building our own code: im2col, layers as classes with a forward map and its adjoint, and a model class; checks before training and training on MNIST
  - Fourier transforms, convolutions and filters: four ways to compute a convolution (loops, patches, separable filters and the FFT), and the learned filters read as frequency responses
  - Implementations with PyTorch and with Keras/TensorFlow, dropout, and a comparison of the three codes with identical weights
  - Equivariance against invariance: what a convolutional classifier does with a digit that has moved
  - Lab/exercise session: work on finalizing the first project, and the notebook of week 7
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week8/week8.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week8/week8.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week8/week8.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week8)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 10, sections 10.9-10.12 (and section 10.13 for filters in Fourier space). See also Goodfellow et al chapter 9 and Raschka et al chapter 14

## Week 9, Friday March 19, 2027. Autoencoders and Principal Component Analysis
  - Autoencoders: networks without labels, encoder, decoder and bottleneck
  - Principal component analysis (PCA): variance maximization, the algorithm by hand, three routes to the same answer, centering and scaling
  - Linear autoencoders perform PCA: two lemmas, the theorem of Ky Fan, and the link to the singular value decomposition (Eckart-Young)
  - What gradient descent finds: the principal subspace but not the principal directions, a landscape with saddles and no bad minima, and learning one direction at a time
  - PCA of real data, and of data with a symmetry
  - Lab/exercise session: work on the first project, and the notebook of week 8
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week9/week9.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week9/week9.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week9/week9.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week9)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 12, sections 12.1-12.4 and 12.8.3. See also Goodfellow et al chapter 14 (and section 2.12 for PCA)

## Friday March 26, 2027. Good Friday (Easter break), public holiday in Norway, no classes

## Week 10, Friday April 2, 2027. Beyond PCA: Nonlinear, Regularized and Convolutional Autoencoders with Codes
  - Nonlinear autoencoders: what the nonlinearity buys over PCA, and the local reconstruction operator
  - Regularized autoencoders: denoising, sparse and contractive; denoising as contraction, and as an estimate of the score of the data (the link to diffusion models)
  - Probabilistic PCA and the road to variational autoencoders
  - Convolutional autoencoders and the transposed convolution, building our own code
  - Implementations with PyTorch and with Keras/TensorFlow, a comparison of the three codes with identical weights, and a look at the latent space
  - Lab/exercise session: work on the projects, and the notebook of week 9
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week10/week10.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week10/week10.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week10/week10.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week10)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 12, sections 12.5-12.8. See also Goodfellow et al chapter 14

## Week 11, Friday April 9, 2027. Transformers: Attention and its Mathematics, Codes, and Attention for Differential Equations
  - From fixed couplings to couplings computed from the data: tokens, queries, keys and values, and scaled dot-product attention
  - The mathematics of attention: attention as an average, permutation equivariance, the quadratic cost, why the scores are divided by the square root of the key dimension, masks and positional encodings
  - Multi-head attention and the transformer block, building our own code with the gradients written by hand
  - Attention and depth: associative recall, a possible two-layer mechanism, and what the attention matrices of the trained model show
  - Implementations with PyTorch and with Keras/TensorFlow, and a comparison of the three codes with identical weights
  - Transformers and differential equations: the heat equation as one attention layer, a learned Green's function for the Poisson equation, and the characteristics of the Burgers equation; applications that fit the course and ideas for the projects
  - Attention and diffusion on a graph, as a first look at graph neural networks (chapter 14 of the lecture notes)
  - Lab/exercise session: work on the projects, and the notebook of week 10
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week11/week11.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week11/week11.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week11/week11.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week11)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 13. See also Raschka et al chapter 16 and Vaswani et al, [Attention is all you need](https://arxiv.org/abs/1706.03762)

## Week 12, Friday April 16, 2027. Deep Generative Models: a Map of the Methods, Energy Models and Boltzmann Machines
  - From discriminative to generative models, maximum likelihood, and a map of the generative methods of the course and how they relate: autoregressive models, normalizing flows, variational autoencoders, diffusion models, energy-based models and generative adversarial networks
  - Energy models: the Boltzmann distribution, the partition function and the free energy, and the gradient of the log-likelihood as a difference of two expectations
  - Reminder on Markov chain Monte Carlo: detailed balance, Metropolis and Gibbs sampling, and how fast a chain forgets where it started
  - Boltzmann machines: an Ising model with learned couplings, what the hidden units add, the restricted Boltzmann machine and its conditional probabilities, and Gaussian-binary machines
  - Lab/exercise session: work on the projects, and the notebook of week 11
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week12/week12.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week12/week12.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week12/week12.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week12)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 15, sections 15.1-15.4. See also Goodfellow et al chapters 16, 17 and 18 and sections 20.1-20.2

## Week 13, Friday April 23, 2027. Training Boltzmann Machines with Codes, and Energy-based Models
  - Contrastive divergence and persistent contrastive divergence, the bias of contrastive divergence and what it costs
  - Building our own code for restricted Boltzmann machines, how to judge a machine when the partition function is out of reach, and training on MNIST
  - Implementations with PyTorch and with Keras/TensorFlow, and a comparison of the codes with identical weights
  - Boltzmann machines and physics: a restricted Boltzmann machine which is the Ising model, machines trained on Ising configurations, and Gaussian-binary machines for continuous data
  - Energy-based models with a neural network as energy: Langevin sampling, maximum likelihood and denoising score matching, and the road to diffusion models
  - Lab/exercise session: work on the projects, and the notebook of week 12
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week13/week13.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week13/week13.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week13/week13.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week13)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 15, sections 15.4.2-15.8. See also Goodfellow et al sections 18.1-18.2 and 20.1-20.7, Foster chapter 7 on energy-based models, and Babcock and Bali chapter 4 for Boltzmann machines with Keras

## Week 14, Friday April 30, 2027. Variational Autoencoders with Codes
  - From autoencoders to generative models: latent-variable models, the evidence and why we need an encoder
  - The evidence lower bound (ELBO) and what it leaves out, the closed form of the Gaussian Kullback-Leibler divergence, and tighter bounds from importance sampling
  - The reparameterization trick, and the variance of the reparameterized and the score-function gradient estimators
  - Building our own code for variational autoencoders with backpropagation through the sampling step, a problem where every term of the bound can be computed, and training on MNIST
  - Implementations with PyTorch and with Keras/TensorFlow, and a comparison of the codes with identical weights and identical noise
  - Variational autoencoders and physics: the latent variable as order parameter of the Ising model, and the energy of the reconstructions compared with a mean-field estimate
  - The two characteristic failures (blurred samples and posterior collapse), and hierarchical variational autoencoders as the road to diffusion models
  - Lab/exercise session: work on the projects, and the notebook of week 13
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week14/week14.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week14/week14.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week14/week14.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week14)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 16. See also Kingma and Welling, [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691), chapters 1-2, Goodfellow et al sections 20.9-20.10, and Foster chapter 3 on variational autoencoders

## Week 15, Friday May 7, 2027. Diffusion Models
  - From hierarchical variational autoencoders to diffusion models: latent variables of the dimension of the data, a fixed encoder and a prior matched by construction
  - The forward process, its marginal and its posterior in closed form, and the noise schedule
  - The training objective: from the evidence lower bound to predicting the noise, the exact minimizer, and noise prediction as an estimate of the score
  - The differential equations behind the model: the Ornstein-Uhlenbeck process, the Fokker-Planck equation for its density (solved numerically and compared with the exact solution), and the reverse-time equation
  - Ancestral sampling with the exact score and what the number of steps costs
  - Building our own code for a diffusion model, with implementations in PyTorch and in Keras/TensorFlow, on data where the exact answer is known, and a comparison of the three codes with identical weights and identical noise
  - Lab/exercise session: work on the projects, and the notebook of week 14
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week15/week15.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week15/week15.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week15/week15.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week15)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 17, sections 17.1-17.3. See also Luo, [Understanding Diffusion Models: A Unified Perspective](https://arxiv.org/abs/2208.11970), Ho et al, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), and Foster chapter 8

## Week 16, Friday May 14, 2027. Diffusion Models with Applications
  - Sampling as the solution of a differential equation: the Fokker-Planck equation as a continuity equation and the probability-flow equation
  - Solvers (Euler, Heun, Runge-Kutta) and their order, DDIM, sampling with few steps, and what the noise of a stochastic sampler is good for
  - The likelihood from the probability-flow equation, with the exact score and with a network
  - Conditional models and classifier-free guidance
  - A U-Net for images, and a conditional diffusion model for handwritten digits
  - Diffusion models and physics: the two-dimensional Ising model with the temperature as condition, compared with the exact partition function of the finite lattice and with the Boltzmann machines and variational autoencoders of weeks 13 and 14
  - Codes in NumPy, PyTorch and Keras/TensorFlow, and three codes which return the same samples
  - Latent diffusion, and strengths and limitations of diffusion models
  - Lab/exercise session: work on the projects, and the notebook of week 15
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week16/week16.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week16/week16.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week16/week16.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week16)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 17, sections 17.2.2, 17.3 and 17.5. See also Song et al, [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456), Song et al, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), and Foster chapter 8

## Week 17, Friday May 21, 2027. Normalizing Flows, and Comparison of Deep Generative Models
  - Normalizing flows: invertible maps, the change of variables and exact likelihoods
  - Coupling layers (RealNVP): building our own code with a hand-written backward pass, implementations in PyTorch and in Keras/TensorFlow, and the checks a flow must pass before and after training
  - Continuous flows as differential equations, the diffusion model as a continuous flow, and flow matching
  - Flows and physics: training on an energy function without data, the variational free energy, and reweighting to exact results, for a lattice field theory in one dimension with the partition function from the transfer matrix
  - The Ising model with an exact likelihood: an autoregressive model compared with the exact entropy and free energy of the finite lattice
  - Summary and comparison of the generative methods of the course: Boltzmann machines and energy-based models, variational autoencoders, diffusion models, normalizing flows and autoregressive models
  - Generative adversarial networks are not lectured in spring 2027; for those interested, see chapter 18 of the lecture notes
  - Lab/exercise session: work on the projects, and the notebook of week 16
  - _Weekly material_ (slides, codes and the exercises of the week): [slides in PDF format](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week17/week17.pdf), [LaTeX source of the slides](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week17/week17.tex), [Jupyter notebook](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/LectureMaterial/WeeklyMaterial/week17/week17.ipynb) and [all files of the week](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial/week17)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 17, sections 17.4-17.5, and chapters 15-17. See also Papamakarios et al, [Normalizing Flows for Probabilistic Modeling and Inference](https://arxiv.org/abs/1912.02762), Goodfellow et al chapter 20, and Foster chapter 6

## Week 18, Friday May 28, 2027. Summary of the Course and Discussion of Projects
  - Summary of the course and perspectives
  - Discussion of and work on the projects
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, to be added to the [weekly material folder](https://github.com/CompPhysics/AdvancedMachineLearning/tree/main/doc/LectureMaterial/WeeklyMaterial)
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapters 8-17 and the concluding chapter
