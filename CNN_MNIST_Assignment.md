Assignment 

Deep Learning 

**Assignment: Implementing a CNN from Scratch** Using TensorFlow/Keras and the MNIST Dataset 

**Course:** Deep Learning **Assignment:** CNN for Handwritten Digit Classification **Total Marks:** 20 **Deadline:** 6 Dec 2026 

# **1 Assignment Overview** 

In this assignment, students will design, implement, train, and evaluate a Convolutional Neural Network (CNN) for handwritten digit classification using the MNIST dataset and the TensorFlow Keras library. 

Students are required to build the CNN architecture themselves using individual CNN layers rather than using a pre-built model or transfer learning. The network must contain exactly **6 Convolutional layers** and **4 Max-Pooling layers** . 

The objective is to understand the architecture of CNNs, the role of convolution and pooling, training neural networks, and evaluating classification performance. 

# **2 Assignment Objectives** 

By completing this assignment, students should be able to: 

-  Understand the architecture of a CNN. 

-  Implement convolutional layers using TensorFlow/Keras. 

-  Understand the role of filters, kernels, activation functions, and pooling. 

-  Build a CNN with multiple convolutional and pooling layers. 

-  Train a CNN on the MNIST dataset. 

-  Evaluate a CNN using classification metrics. 

-  Analyze the effect of CNN depth on handwritten digit classification. 

# **3 Problem Statement** 

Develop a CNN-based classification system that recognizes handwritten digits (0–9) from the MNIST dataset. 

Your model must be implemented using TensorFlow Keras and must contain: 

-  **6 Convolutional (Conv2D) layers** 

-  **4 MaxPooling2D layers** 

-  At least one fully connected (Dense) layer 

1 

Assignment 

Deep Learning 

-  An output layer containing 10 neurons 

The model should be trained to classify handwritten digits into one of the ten classes: 0, 1, 2, . . . , 9. 

# **4 Dataset** 

Use the **MNIST Handwritten Digits Dataset** , available directly through TensorFlow/Keras. The dataset contains: 

-  60,000 training images 

-  10,000 testing images 

-  Image size: 28 _×_ 28 pixels 

-  Single-channel grayscale images 

-  10 classes representing digits from 0 to 9 

Students must load the dataset directly using TensorFlow/Keras. 

# **5 Required CNN Architecture** 

Students must implement a CNN containing exactly six convolutional layers and four max-pooling layers. The following architecture is suggested: 

|**Layer**|**Type**|**Configuration**|
|---|---|---|
|Input|Input Layer|28_×_28_×_1|
|1|Conv2D|32 filters, 3_×_3, ReLU|
|2|Conv2D|32 filters, 3_×_3, ReLU|
|3|MaxPooling2D|2_×_2|
|4|Conv2D|64 filters, 3_×_3, ReLU|
|5|Conv2D|64 filters, 3_×_3, ReLU|
|6|MaxPooling2D|2_×_2|
|7|Conv2D|128 filters, 3_×_3, ReLU|
|8|MaxPooling2D|2_×_2|
|9|Conv2D|128 filters, 3_×_3, ReLU|
|10|MaxPooling2D|2_×_2|
|11|Flatten|Flatten feature maps|
|12|Dense|128 neurons, ReLU|
|13|Dropout|0.5|
|14|Dense|10 neurons, Softmax|



Students may modify filter sizes, the number of filters, or the placement of layers, provided that the final model contains exactly six Conv2D layers and four MaxPooling2D layers and is capable of processing MNIST images. 

2 

Assignment 

Deep Learning 

# **6 Implementation Tasks** 

## **Task 1: Load the MNIST Dataset** 

Load the dataset using TensorFlow/Keras: 

```
from tensorflow.keras.datasets import mnist
```

```
(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

Students must: 

1. Load the training and testing datasets. 

2. Display the shapes of the training and testing datasets. 

3. Display at least 10 sample images. 

4. Display the corresponding labels. 

## **Task 2: Data Preprocessing** 

Perform the following preprocessing operations: 

1. Normalize image pixel values to the range [0 _,_ 1]. 

2. Reshape the images to include a channel dimension. 

3. Verify the resulting dimensions of the datasets. 

The images must be converted from 28 _×_ 28 to 28 _×_ 28 _×_ 1. 

Students should explain why normalization and reshaping are necessary for CNN training. 

## **Task 3: Build the CNN Architecture** 

Implement the CNN using TensorFlow Keras. Students must: 

-  Implement all six Conv2D layers. 

-  Implement all four MaxPooling2D layers. 

-  Use ReLU activation in convolutional layers. 

-  Implement a Flatten layer. 

-  Implement at least one Dense hidden layer. 

-  Implement a Softmax output layer with 10 neurons. 

**Restriction:** Students are not allowed to use pretrained models, transfer learning, or ready-made CNN architectures such as VGG, ResNet, or MobileNet. 

3 

Assignment 

Deep Learning 

## **Task 4: Compile the Model** 

Compile the CNN using an appropriate optimizer, loss function, and evaluation metric: 

-  **Optimizer:** Adam 

-  **Loss Function:** Sparse Categorical Crossentropy 

-  **Evaluation Metric:** Accuracy 

Students must explain why Sparse Categorical Crossentropy is appropriate for this problem. 

## **Task 5: Train the CNN** 

Train the model using the training dataset. Students should: 

-  Train for at least 10 epochs. 

-  Use a batch size of 32 or 64. 

-  Use a validation split of 10% or 20%. 

-  Record training and validation accuracy. 

-  Record training and validation loss. 

Students should experiment with at least one different hyperparameter, such as: 

-  Batch size 

-  Number of epochs 

-  Learning rate 

-  Number of filters 

## **Task 6: Evaluate the Model** 

Evaluate the trained model using the test dataset. Students must report: 

-  Test accuracy 

-  Test loss 

-  Confusion matrix 

-  Classification report, including precision, recall, and F1-score 

Students must identify which digits the model classifies most accurately and which digits result in the most misclassifications. 

4 

Assignment 

Deep Learning 

## **Task 7: Visualize Training Performance** 

Plot the following graphs: 

1. Training Accuracy vs. Validation Accuracy 

2. Training Loss vs. Validation Loss 

Students must interpret the graphs and explain whether their model demonstrates signs of overfitting or underfitting. 

## **Task 8: Test the Model on Sample Images** 

Select at least 10 images from the test dataset and display: 

-  The input image 

-  Actual digit 

-  Predicted digit 

-  Whether the prediction is correct or incorrect 

Students must demonstrate that the model can classify handwritten digits successfully. 

# **7 Suggested Implementation Structure** 

Students are encouraged to organize their code into the following sections: 

- `# 1. Import Libraries` 

- `# 2. Load MNIST Dataset` 

- `# 3. Data Preprocessing` 

- `# 4. Visualize Dataset` 

- `# 5. Build CNN Model` 

- `# 6. Display Model Summary` 

- `# 7. Compile Model` 

- `# 8. Train Model` 

- `# 9. Plot Accuracy and Loss` 

- `# 10. Evaluate Model` 

- `# 11. Generate Confusion Matrix` 

- `# 12. Generate Classification Report` 

- `# 13. Test Model on Sample Images` 

# **8 Submission Requirements** 

Students must submit: 

-  Python source code ( `.py` ) or Jupyter Notebook ( `.ipynb` ). 

-  CNN model summary. 

-  Training and validation accuracy/loss graphs. 

5 

Assignment 

Deep Learning 

-  Confusion matrix. 

-  Classification report. 

-  Results of prediction on at least 10 test images. 

-  Assignment report in PDF format. 

## **Report Structure** 

The report must contain the following sections: 

1. Introduction 

2. Dataset Description 

3. Data Preprocessing 

4. CNN Architecture 

5. Model Summary 

6. Training Configuration 

7. Experimental Results 

8. Confusion Matrix Analysis 

9. Discussion of Results 

10. Conclusion 

# **9 Assessment Rubric** 

|**Assessment Component**|**Marks**|
|---|---|
|Dataset loading and preprocessing|2|
|CNN implementation (6 Conv2D layers)|4|
|CNN implementation (4 MaxPooling2D layers)|3|
|Model compilation and training|3|
|Model evaluation and classification report|3|
|Visualization of accuracy and loss|2|
|Sample predictions and analysis|1|
|Report quality and presentation|2|
|**Total**|**20**|



6 

Assignment 

Deep Learning 

# **10 Additional Challenge (Optional)** 

Students may attempt the following additional experiments: 

-  Compare two CNN architectures with different numbers of filters. 

-  Investigate the impact of Dropout on model performance. 

-  Compare Adam with SGD. 

-  Investigate the impact of removing one MaxPooling layer. 

-  Save the trained model and load it to predict new handwritten digits. 

   - Students should report the results of their experiments and explain their observations. 

# **11 Assignment Instructions** 

-  Implement the CNN architecture yourself using TensorFlow/Keras. 

-  Do not copy a complete CNN implementation from online sources. 

-  You may consult TensorFlow/Keras documentation for individual layer usage. 

-  Clearly explain the architecture and the purpose of each major component. 

-  Submit your work before the deadline announced by the instructor. 

-  Be prepared to demonstrate your implementation and explain your code during evaluation. 

**Build, Train, Experiment, and Analyze!** 

7 

