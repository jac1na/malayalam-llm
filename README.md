# Lightweight Malayalam Large Language Model with Question Answering Chatbot

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-4.2-brightgreen)](https://www.djangoproject.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)](https://pytorch.org/)
[![GitHub Stars](https://img.shields.io/badge/Stars-0-blue?logo=github)](https://github.com/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)](LICENSE)

## Project Overview

This final-year B.Tech AI & Data Science project presents a lightweight Malayalam question answering system implemented as a Django web application. The solution blends a custom Transformer-based decoder model with a retrieval mechanism to answer Malayalam queries through a conversational chat interface.

The project is designed for low-resource Malayalam language processing, emphasizing custom tokenizer support, a local deployment-ready web UI, and a practical demonstration of retrieval-augmented generation.

## Features

- Malayalam question answering via chat interface
- Custom Transformer decoder implemented in PyTorch
- Retrieval-Augmented Generation (RAG) style semantic retrieval
- Django web application with user authentication
- Login, signup, profile view, and chat interface
- REST-style backend endpoints for chat interactions
- Lightweight inference pipeline suitable for the project scope

## System Architecture

The application is divided into three main layers:

1. **Data and Tokenizer**
   - Custom Malayalam tokenizer built using SentencePiece
   - Training dataset stored in `royalml/ml_llm_implementation/dataset.txt` and JSON samples

2. **Model**
   - Transformer decoder model implemented from scratch in PyTorch
   - Retrieval mechanism based on semantic similarity using Sentence Transformers
   - Fallback generation for novel queries when retrieval confidence is low

3. **Web Interface**
   - Django backend in `royalml/myapp/`
   - User-facing templates in `royalml/templates/`
   - Chat endpoints for sending and receiving messages

## Technologies Used

- Python
- PyTorch
- Django
- NumPy
- SentencePiece
- SQLite
- HTML
- CSS
- JavaScript

## Project Structure

```text
royalml/
├── manage.py
├── mls/
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── myapp/
│   ├── chat.py
│   ├── chatnew.py
│   ├── model.py
│   ├── tokenizer.py
│   ├── train.py
│   ├── run_train.py
│   ├── urls.py
│   ├── views.py
│   ├── requirements.txt
│   ├── templates/
│   └── static/
├── ml_llm_implementation/
│   ├── tokenizer_train.py
│   ├── train.py
│   ├── predict.py
│   ├── tokenizer_load.py
│   ├── model.py
│   ├── ml.model
│   ├── ml.vocab
│   └── dataset.txt
├── kill/
│   ├── tokenizer.json
│   ├── best_model.pt
│   └── final_model.pt
├── media/
│   ├── Screenshot 2026-07-25 224038.png
│   ├── Screenshot 2026-07-25 230202.png
│   ├── Screenshot 2026-07-25 230517.png
│   └── Malayalam_llm_working.mp4
└── templates/
    ├── login.html
    ├── signup.html
    ├── userhome.html
    ├── chat.html
    └── profile/*.html
```

> Note: Large datasets and pretrained model files are not included in the repository due to GitHub size constraints. Use the provided training scripts to build the model locally.

## Installation

```bash
cd "royalml"
myenv\Scripts\activate
pip install -r myapp\requirements.txt
```

## Requirements

The primary dependencies are listed in `royalml/myapp/requirements.txt` and include:

- torch
- sentence-transformers
- transformers

Additional dependencies may include:

- Django
- numpy
- sentencepiece

## How to Run the Project

1. Activate the virtual environment:

```bash
cd "royalml"
myenv\Scripts\activate
```

2. Apply database migrations:

```bash
python manage.py migrate
```

3. Start the Django server:

```bash
python manage.py runserver
```

4. Open the application in a browser:

- Login: `http://127.0.0.1:8000/myapp/login_get/`
- Home: `http://127.0.0.1:8000/myapp/userhome/`
- Chat: `http://127.0.0.1:8000/myapp/chat/`

## Model Training

Train the tokenizer and model before attempting inference. Example commands:

```bash
cd "royalml"
python ml_llm_implementation\tokenizer_train.py
python ml_llm_implementation\train.py --data ml_llm_implementation\dataset.txt --output_dir kill
```

After training, confirm the generated artifacts are placed in `royalml/kill/`:

- `kill/tokenizer.json`
- `kill/best_model.pt`

If your training output uses different filenames, update the model paths in `royalml/myapp/chat.py` or `royalml/myapp/chatnew.py`.

## Example Usage

1. Login or register through the web UI.
2. Navigate to the home screen.
3. Open the chat page and ask a Malayalam question.
4. The system will return an answer using retrieval + generation.

Example chat flow:

```text
User: കേരളത്തിന്റെ തലസ്ഥാനം എവിടെയാണ്?
Bot: കേരളത്തിന്റെ തലസ്ഥാനം തിരുവനന്തപുരം ആണ്.
```

## Media Demonstration

### Home Screen

![Home screen](royalml/media/Screenshot%202026-07-25%20224038.png)

### Chat Screen

![Chat screen 1](royalml/media/Screenshot%202026-07-25%20230202.png)

![Chat screen 2](royalml/media/Screenshot%202026-07-25%20230517.png)

### Demo Video

<video controls width="640">
  <source src="royalml/media/Malayalam_llm_working.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

## Future Improvements

- Add a production-ready Docker deployment setup
- Improve response quality with larger Malayalam datasets
- Add multilingual support and user session history
- Optimize inference performance for CPU-only environments
- Add automated tests for model and web endpoints

## License

Copyright © 2026 JASINA. All Rights Reserved.

This repository is intended solely for educational review.

No permission is granted to modify, redistribute, or use this source code, in whole or in part, without prior written permission from the author.

## 👨‍💻 Author

**Jasina**

B.Tech in Artificial Intelligence and Data Science

- 📧 Email: jazsina7@gmail.com
- 💼 LinkedIn: https://linkedin.com/in/jasina
- 🐙 GitHub: https://github.com/jac1n

---

*This README is designed for recruiters and technical reviewers to understand the model, Django integration, training workflow, and project scope clearly.*
