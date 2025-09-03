# 📰 News Title Classifier

A machine learning project that classifies news headlines into 4 categories using TF-IDF vectorization and Logistic Regression.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-v1.28+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-v1.3+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Project Overview

This project implements a text classification system that can categorize news headlines into one of four categories:
- **World** - International news and events
- **Sports** - Sports-related news
- **Business** - Financial and business news  
- **Sci/Tech** - Science and technology news

The model achieves **92% accuracy** on the test set using TF-IDF features with Logistic Regression.

## 📊 Dataset

The project uses the AG News dataset containing:
- **Training set**: 120,000 news articles
- **Test set**: 7,600 news articles
- **Features**: Title and Description of news articles
- **Classes**: 4 balanced categories

## 🛠️ Tech Stack

- **Python 3.8+**
- **Machine Learning**: scikit-learn, pandas, numpy
- **Web Interface**: Streamlit
- **Data Analysis**: matplotlib, seaborn
- **Model Persistence**: joblib

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd news-title-classifier
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the Streamlit app**
```bash
streamlit run src/newsclf/app.py
```

4. **Or use the CLI interface**
```bash
python src/newsclf/cli.py --title "Apple releases new iPhone" --desc "Latest smartphone with improved camera"
```

## 💻 Usage

### Web Interface
The Streamlit app provides an intuitive interface where you can:
- Enter a news title
- Optionally add a description
- Get instant predictions with confidence scores

### Command Line Interface
```bash
python src/newsclf/cli.py --title "Your news title here" --desc "Optional description"
```

**Example:**
```bash
python src/newsclf/cli.py --title "Tesla stock surges after earnings report" --desc "Electric vehicle company beats expectations"
```

Output:
```
📢 Prediction: Business
✅ Confidence: 0.892
```

## 📁 Project Structure

```
news-title-classifier/
├── data/
│   ├── train.csv              # Training dataset
│   └── test.csv               # Test dataset
├── models/
│   ├── lr_tfidf.joblib        # Trained model
│   └── labels.json            # Label mappings
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_baseline_and_tuning.ipynb  # Model training & tuning
│   └── reports/               # Generated reports
├── src/newsclf/
│   ├── app.py                 # Streamlit web application
│   └── cli.py                 # Command line interface
├── reports/
│   └── model_comparison_grouped.png   # Model performance visualization
├── requirements.txt           # Python dependencies
└── README.md                 # Project documentation
```

## 🧪 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 89.2% | 0.89 | 0.89 | 0.89 |
| **Logistic Regression** | **92.0%** | **0.92** | **0.92** | **0.92** |

### Per-Class Performance (Logistic Regression)
| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| World | 0.94 | 0.91 | 0.92 | 1900 |
| Sports | 0.95 | 0.98 | 0.97 | 1900 |
| Business | 0.89 | 0.88 | 0.89 | 1900 |
| Sci/Tech | 0.90 | 0.90 | 0.90 | 1900 |

## 🔬 Model Details

### Feature Engineering
- **TF-IDF Vectorization** with:
  - Max features: 40,000
  - N-gram range: (1, 2) - unigrams and bigrams
  - Min document frequency: 2
  - Sublinear TF scaling: enabled
  - English stop words removed

### Model Selection
- **Algorithm**: Logistic Regression with L2 regularization
- **Regularization parameter (C)**: 1.0
- **Solver**: liblinear (optimized for small datasets)
- **Cross-validation**: 3-fold CV for hyperparameter tuning

### Training Process
1. **Data preprocessing**: Text cleaning and concatenation
2. **Feature extraction**: TF-IDF vectorization
3. **Model training**: Grid search with cross-validation
4. **Evaluation**: Test set performance analysis

## 📈 Exploratory Data Analysis

The notebooks contain comprehensive analysis including:
- **Class distribution**: Balanced dataset with equal samples per class
- **Text length analysis**: Average title and description lengths
- **Feature importance**: Most discriminative terms per category
- **Model comparison**: Performance across different algorithms

## 🔧 Development

### Running Notebooks
```bash
jupyter notebook notebooks/
```

### Model Retraining
To retrain the model with new data:
1. Update the datasets in `data/`
2. Run `notebooks/02_baseline_and_tuning.ipynb`
3. The new model will be saved to `models/`

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **AG News Dataset** - Reuters news categorization dataset
- **scikit-learn** - Machine learning library
- **Streamlit** - Web application framework
- **Hugging Face** - For inspiration on text classification approaches

## 📞 Contact

- **Project Link**: [https://github.com/yourusername/news-title-classifier](https://github.com/yourusername/news-title-classifier)
- **Issues**: [https://github.com/yourusername/news-title-classifier/issues](https://github.com/yourusername/news-title-classifier/issues)

---

⭐ **Star this repository if you found it helpful!**
