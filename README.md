# AI Tools Assignment: Mastering the AI Toolkit 🛠️🧠

This repository contains a comprehensive solution to the AI Tools and Applications assignment, demonstrating proficiency in various AI frameworks and tools.

## 📋 Assignment Overview

**Theme**: Mastering the AI Toolkit
**Type**: Group Work (3-5 people)
**Deadline**: 7 days

## 🗂️ Project Structure

```
AI-week3-project/
├── Part1_Theoretical/
│   └── theoretical_answers.md          # Answers to theoretical questions
├── Part2_Practical/
│   ├── Task1_Scikit_Learn/
│   │   ├── iris_classification.ipynb   # Iris classification notebook
│   │   └── iris_classification.py      # Python script version
│   ├── Task2_Deep_Learning/
│   │   ├── mnist_cnn_tensorflow.ipynb  # TensorFlow implementation
│   │   ├── mnist_cnn_pytorch.ipynb     # PyTorch implementation
│   │   └── model_predictions/          # Visualization outputs
│   └── Task3_NLP/
│       ├── amazon_reviews_nlp.ipynb    # spaCy NLP analysis
│       └── sample_outputs/             # NER and sentiment results
├── Part3_Ethics/
│   ├── ethical_analysis.md             # Bias identification and mitigation
│   └── troubleshooting_challenge.py    # Debugged TensorFlow code
├── Bonus_Deployment/
│   ├── app.py                          # Streamlit web application
│   ├── model/                          # Saved MNIST model
│   └── requirements_app.txt            # App-specific dependencies
├── requirements.txt                     # Project dependencies
├── REPORT.md                           # Comprehensive PDF report (markdown version)
└── README.md                           # This file
```

## 🎯 Assignment Components

### Part 1: Theoretical Understanding (40%)
- **Q1**: TensorFlow vs PyTorch comparison
- **Q2**: Jupyter Notebooks use cases
- **Q3**: spaCy advantages in NLP
- **Comparative Analysis**: Scikit-learn vs TensorFlow

### Part 2: Practical Implementation (50%)
- **Task 1**: Classical ML with Scikit-learn (Iris Dataset)
- **Task 2**: Deep Learning CNN (MNIST Dataset)
- **Task 3**: NLP with spaCy (Amazon Reviews)

### Part 3: Ethics & Optimization (10%)
- Bias identification and mitigation strategies
- TensorFlow debugging challenge

### Bonus Task (Extra 10%)
- Web deployment with Streamlit

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8+
pip
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AI-week3-project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download spaCy model:
```bash
python -m spacy download en_core_web_sm
```

### Running the Code

#### Task 1: Iris Classification
```bash
cd Part2_Practical/Task1_Scikit_Learn
python iris_classification.py
# Or open iris_classification.ipynb in Jupyter
```

#### Task 2: MNIST CNN
```bash
cd Part2_Practical/Task2_Deep_Learning
# Open mnist_cnn_tensorflow.ipynb or mnist_cnn_pytorch.ipynb
```

#### Task 3: NLP Analysis
```bash
cd Part2_Practical/Task3_NLP
# Open amazon_reviews_nlp.ipynb
```

#### Bonus: Streamlit App
```bash
cd Bonus_Deployment
pip install -r requirements_app.txt
streamlit run app.py
```

## 📊 Results Summary

### Task 1: Iris Classification
- **Accuracy**: ~97%
- **Precision**: ~97%
- **Recall**: ~97%

### Task 2: MNIST CNN
- **Test Accuracy**: >95% (Target achieved)
- **Model**: Convolutional Neural Network
- **Framework**: TensorFlow & PyTorch implementations

### Task 3: NLP Analysis
- **NER**: Successfully extracted product names and brands
- **Sentiment Analysis**: Rule-based positive/negative classification

## 📝 Deliverables

1. ✅ **Code**: Well-commented Jupyter notebooks and Python scripts
2. ✅ **Report**: REPORT.md with answers, screenshots, and ethical reflection
3. ✅ **Presentation**: 3-minute video explaining approach
4. ✅ **Bonus**: Streamlit web application

## 🛠️ Technologies Used

- **TensorFlow**: Deep learning framework for MNIST CNN
- **PyTorch**: Alternative deep learning implementation
- **Scikit-learn**: Classical machine learning for Iris classification
- **spaCy**: Natural language processing for NER and sentiment analysis
- **Streamlit**: Web application deployment
- **Jupyter**: Interactive development environment

## 👥 Team Members

[Add your team members here]
- Member 1: [Name] - [Role]
- Member 2: [Name] - [Role]
- Member 3: [Name] - [Role]

## 📚 Resources

- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [spaCy Documentation](https://spacy.io/api)

## 📄 License

This project is for educational purposes as part of the AI Tools and Applications course.

## 🙏 Acknowledgments

- Course instructors and TAs
- Open-source AI community
- Kaggle for datasets

---

**Note**: This assignment demonstrates mastery of essential AI tools used in industry, from classical ML to deep learning and NLP.
