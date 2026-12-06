# Advanced Machine Learning and Data Analysis for the Physical Sciences

This repository contains information about the course FYS5429/9429,
Advanced Machine Learning and Data Analysis for the Physical Sciences,
spanning from weekly plans to lecture material and various reading
assignments.  The emphasis is on deep learning algorithms, starting
with the mathematics of neural networks (NNs), moving on to
convolutional NNs (CNNs) and recurrent NNs (RNNs), autoencoders,
transformers and other dimensionality reduction methods, to finally
discuss generative methods. These include Boltzmann machines,
variational autoencoders, diffusion models, normalizing flows and
generative adversarial networks.

The schedule is adaptive and the lecture plan for the spring 2027
(see below) follows the plan from the spring 2026. The course can also
be used as a self-study course and besides the lectures, many of you
may wish to independently work on your own projects related to for
example your thesis or research.

![alt text](https://github.com/CompPhysics/AdvancedMachineLearning/blob/main/doc/images/image001.jpg?raw=true)

### Lecture notes in PDF format, as a Jupyter-book, programs, and weekly material
- [Lecture notes in PDF format](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf) (Machine Learning and the Physical Sciences; chapters 8-17 cover the topics of this course)
- [Lecture notes as Jupyter-book](https://educationalmaterialuio.github.io/MachineLearningUiO/doc/LectureNotes/_build/html/intro.html) (notebooks for each chapter)
- [Programs for each chapter of the lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/tree/main/doc/BookML/BookPrograms)
- Weekly material (slides and Jupyter notebook for each week), links to be added, see also schedule below

### Other textbooks used:
- Goodfellow, Bengio and Courville, Deep Learning, see https://www.deeplearningbook.org/
- Sebastian Raschka, Yuxi Liu and Vahid Mirjalili, Machine Learning with PyTorch and Scikit-Learn, see https://www.packtpub.com/product/machine-learning-with-pytorch-and-scikit-learn/9781801819312 and https://sebastianraschka.com/blog/2022/ml-pytorch-book.html
- David Foster, Generative Deep Learning, see https://www.oreilly.com/library/view/generative-deep-learning/9781098134174/
- Babcock and Bali, Generative AI with Python and TensorFlow 2, see https://github.com/PacktPublishing/Hands-On-Generative-AI-with-Python-and-TensorFlow-2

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
- Feed forward neural networks and their mathematics (NNs)
- Neural networks for differential equations and physics-informed neural networks (PINNs)
- Convolutional neural networks (CNNs)
- Recurrent neural networks (RNNs)
- Autoencoders and principal component analysis
- Transformers

### Deep learning, generative methods
- Basics of generative models
- Boltzmann machines and energy-based methods
- Variational autoencoders (VAEs)
- Diffusion models
- Normalizing flows
- Generative adversarial networks (GANs)

### Reinforcement learning and AI agents for science
- These topics are not covered here. They are the topics of the new course FYS4425, Reinforcement Learning and Agentic AI for the Physical Sciences
- For AI agents for science, these lectures are excellent, see https://agents4science.github.io/Class/curriculum.html
- For reinforcement learning, see Sutton and Barto, Reinforcement Learning: An Introduction, https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf

## Week 1, Friday January 22, 2027. Presentation of the Course, Review of Neural Networks and Deep Learning, and Discussion of Possible Projects
  - Presentation of the course and overview
  - Discussion of possible projects
  - Deep learning and neural networks, basic equations
  - Mathematics of deep learning, basics of neural networks and writing a neural network code
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 8. See also Goodfellow et al chapters 6 and 7 and Raschka et al chapter 11

## Week 2, Friday January 29, 2027. Mathematics of Deep Learning and Neural Networks for Differential Equations
  - Mathematics of deep learning, basics of neural networks and writing a neural network code
  - Automatic differentiation and PyTorch
  - Solving differential equations with neural networks
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapters 8 and 9. See also Goodfellow et al chapters 6 and 7 and Raschka et al chapter 11. For PyTorch see Raschka et al chapter 12

## Week 3, Friday February 5, 2027. Neural Networks and Physics-Informed Neural Networks
  - Neural networks for ordinary and partial differential equations
  - Basic setup of physics-informed neural networks (PINNs), with a discussion of projects
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 9. See also Goodfellow et al chapters 6 and 7 and Raschka et al chapter 11. For PyTorch see Raschka et al chapter 12

## Week 4, Friday February 12, 2027. Mathematics of Convolutional Neural Networks
  - Mathematics of convolutional neural networks (CNNs)
  - Convolutions, filters, pooling and the architecture of a CNN
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 10. See also Goodfellow et al chapter 9 and Raschka et al chapter 13

## Week 5, Friday February 19, 2027. Convolutional Neural Networks with Codes and Start of Recurrent Neural Networks
  - Mathematics of CNNs and discussion of codes
  - Recurrent neural networks (RNNs), first encounter
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapters 10 and 11. See also Goodfellow et al chapters 9 and 10 and Raschka et al chapter 13

## Week 6, Friday February 26, 2027. Mathematics of Recurrent Neural Networks
  - Mathematics of recurrent neural networks
  - Backpropagation through time
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 11. See also Goodfellow et al chapters 9 and 10 and Raschka et al chapters 14 and 15

## Week 7, Friday March 5, 2027. Recurrent Neural Networks and Long Short-Term Memory
  - Recurrent neural networks, mathematics and codes
  - Long short-term memory (LSTM) and RNNs
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 11. See also Goodfellow et al chapter 10 and Raschka et al chapters 15 and 18

## Week 8, Friday March 12, 2027. Autoencoders and Principal Component Analysis
  - Autoencoders (AEs) and principal component analysis (PCA)
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 12. See also Goodfellow et al chapter 14 and Raschka et al chapter 18

## Week 9, Friday March 19, 2027. Autoencoders, Links with PCA and Implementations
  - Autoencoders and links with principal component analysis
  - Discussion of implementations of autoencoders
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 12. See also Goodfellow et al chapter 14

## Friday March 26, 2027. Good Friday (Easter break), public holiday in Norway, no classes

## Week 10, Friday April 2, 2027. Transformers
  - Summary of autoencoders
  - Attention and the mathematics of transformers
  - Discussion of codes
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 13. See also Raschka et al chapter 16

## Week 11, Friday April 9, 2027. Deep Generative Models and Boltzmann Machines
  - Generative models, basic equations and survey of the methods to be covered
  - Restricted Boltzmann machines
  - Reminder on Markov chain Monte Carlo and Gibbs sampling
  - Discussion of various Boltzmann machines
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 14. See also Goodfellow et al chapters 16, 17 and 18

## Week 12, Friday April 16, 2027. Energy-based Models and Boltzmann Machines with Codes
  - Reminder from the previous week on energy-based models
  - Discussion of codes for Boltzmann machines
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 14. See also Goodfellow et al sections 18.1-18.2 and 20.1-20.7, Foster chapter 7 on energy-based models, and Babcock and Bali chapter 4 for Boltzmann machines with Keras

## Week 13, Friday April 23, 2027. Variational Autoencoders
  - From autoencoders to variational autoencoders (VAEs)
  - The evidence lower bound and the training of VAEs, with codes
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 15. See also Goodfellow et al sections 20.10-20.14

## Week 14, Friday April 30, 2027. Diffusion Models
  - Diffusion models, basic mathematics
  - The forward and the reverse process
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 16. See also Foster chapter 8

## Week 15, Friday May 7, 2027. Diffusion Models with Codes and Normalizing Flows
  - Reminder from last week on diffusion models and discussion of codes
  - Normalizing flows
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 16. See also Foster chapters 6 and 8

## Week 16, Friday May 14, 2027. Generative Adversarial Networks
  - Generative adversarial networks (GANs), basic mathematics
  - Training of GANs and discussion of codes
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 17. See also Goodfellow et al section 20.10.4 and Foster chapter 4

## Week 17, Friday May 21, 2027. Generative Adversarial Networks with Codes and Summary of Deep Generative Models
  - GANs, discussion of codes and reminder from last week
  - Summary and comparison of the generative methods of the course
  - Lab/exercise session: work on the second project
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapter 17. See also Foster chapter 4

## Week 18, Friday May 28, 2027. Summary of the Course and Discussion of Projects
  - Summary of the course and perspectives
  - Discussion of and work on the projects
  - _Weekly material_ (slides, codes and the exercises of the week): slides in PDF format and Jupyter notebook, links to be added
  - _Reading recommendation_: [Lecture notes](https://github.com/EducationalMaterialUiO/MachineLearningUiO/blob/main/doc/BookML/Lecturebook.pdf), chapters 8-17 and the concluding chapter
