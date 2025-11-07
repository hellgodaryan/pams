# Spam Detection using Deep Learning and Full-Stack Web Application

This project implements a **spam detection system** using **Deep Learning (CNN)** with a modern **full-stack web application** to accurately classify spam messages in real-time with interactive visualizations and analytics.

---

## Project Overview

The system leverages a **Convolutional Neural Network (CNN)** for deep text pattern recognition combined with a responsive React-based frontend and FastAPI backend.  
It provides an **interactive web interface** that supports single message analysis, batch file processing, real-time statistics, and comprehensive performance visualizations.

---

## Features

### **Deep Learning (CNN)**
- Custom Keras-based CNN model with advanced tokenization for textual message data
- Real-time spam classification with confidence scoring
- Support for single message analysis and batch detection (CSV/TXT files)
- Model hot-reload capability without server restart

### **Full-Stack Web Application**

**Backend (FastAPI):**
- High-performance RESTful API with automatic documentation
- Real-time prediction endpoints with sub-second response times
- Batch processing support for up to 100 messages
- File upload support (CSV, TXT formats)
- Comprehensive error handling and logging
- CORS-enabled for seamless frontend integration

**Frontend (React + Vite):**
- Modern, responsive UI with dark/light mode support
- Real-time prediction results with confidence visualization
- Interactive dashboard with multiple chart types:
  - **Performance Radar Chart**: Model metrics (Accuracy, Precision, Recall, F1-Score)
  - **Timeline Chart**: Confidence trends over last 10 predictions
  - **Distribution Pie Chart**: Spam vs Ham message breakdown
  - **Confidence Bar Chart**: Distribution across confidence ranges
- Prediction history panel (last 20 predictions)
- File upload interface for batch processing
- Statistics cards with key metrics

### **API Endpoints**
- `POST /predict` - Analyze single message
- `POST /predict/batch` - Analyze multiple messages
- `POST /predict/file` - Upload and process CSV/TXT files
- `GET /statistics` - Retrieve model metrics and prediction stats
- `DELETE /history` - Clear prediction history
- `PUT /model/reload` - Hot-reload the CNN model
- `GET /health` - Health check endpoint

---

## Technology Stack

### Backend
- **FastAPI** - Modern, high-performance web framework
- **TensorFlow/Keras** - Deep learning framework
- **Uvicorn** - Lightning-fast ASGI server
- **Pydantic** - Data validation and serialization
- **NumPy** - Numerical computations

### Frontend
- **React 19** - UI library
- **Vite** - Next-generation frontend tooling
- **Axios** - HTTP client
- **Recharts** - Data visualization library
- **Tailwind CSS** - Utility-first CSS framework
- **Lucide React** - Beautiful icon library

---

## Environment Setup

### Prerequisites
- Python 3.11 or higher
- Node.js 20 or higher
- npm or yarn package manager

### Backend Setup

```bash
cd SpamDetection-fullstack-main/backend

# Install Python dependencies
pip install -r requirements.txt
```

**Dependencies:**
```txt
fastapi==0.115.0
uvicorn[standard]==0.32.0
tensorflow==2.18.0
numpy==1.26.4
pydantic==2.9.0
python-multipart==0.0.12
```

### Frontend Setup

```bash
cd SpamDetection-fullstack-main/frontend

# Install Node.js dependencies
npm install
```

---

## How to Run

### **Starting the Application**

You need to run **two terminals** simultaneously:

#### Terminal 1 - Backend Server
```bash
cd SpamDetection-fullstack-main/backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The backend API will be available at `http://localhost:8000`  
API documentation (Swagger UI): `http://localhost:8000/docs`

#### Terminal 2 - Frontend Development Server
```bash
cd SpamDetection-fullstack-main/frontend
npm run dev
```

The web application will be available at `http://localhost:5000`

---

## Project Structure

```
SpamDetection-fullstack-main/
├── backend/
│   ├── app/
│   │   ├── core/              # Core business logic
│   │   │   ├── model_loader.py    # CNN model loading
│   │   │   ├── predictor.py       # Prediction logic
│   │   │   ├── preprocessor.py    # Text preprocessing
│   │   │   └── state.py           # Global state management
│   │   ├── routes/            # API endpoints
│   │   │   ├── predict_routes.py  # Prediction endpoints
│   │   │   ├── management_routes.py  # Stats & management
│   │   │   └── health_routes.py   # Health checks
│   │   ├── schemas/           # Pydantic models
│   │   │   ├── request_models.py  # Request validation
│   │   │   └── response_models.py # Response models
│   │   ├── utils/             # Utilities
│   │   │   ├── helpers.py
│   │   │   └── logger.py
│   │   └── main.py            # FastAPI application
│   ├── models/                # Trained models
│   │   ├── cnn_spam_model.keras   # CNN model file
│   │   └── cnn_tokenizer.pkl      # Tokenizer
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/        # React components
│   │   │   ├── Charts/        # Visualization components
│   │   │   │   ├── ConfidenceChart.jsx
│   │   │   │   ├── DistributionChart.jsx
│   │   │   │   ├── PerformanceChart.jsx
│   │   │   │   └── TimelineChart.jsx
│   │   │   ├── PredictionForm.jsx
│   │   │   ├── PredictionResult.jsx
│   │   │   ├── StatsCards.jsx
│   │   │   └── HistoryPanel.jsx
│   │   ├── services/          # API integration
│   │   │   └── api.js
│   │   ├── App.jsx            # Main application
│   │   └── main.jsx           # Entry point
│   ├── package.json
│   └── vite.config.js
│
└── README.md
```

---

## Usage Examples

### Single Message Analysis
1. Navigate to the web interface
2. Type or paste a message in the input field
3. Click "Analyze Message"
4. View the prediction result with confidence score

**Example Messages:**
- **Spam**: "CONGRATULATIONS! You've WON $1,000,000! Click here NOW to claim your prize!!!"
- **Ham**: "Hey, are we still meeting for coffee tomorrow at 3pm?"

### Batch File Processing
1. Prepare a `.txt` or `.csv` file with messages
2. Click the file upload area
3. Select your file
4. View results for all messages in the batch

**File Format (TXT):**
```
Message 1 text here
Message 2 text here
Message 3 text here
```

**File Format (CSV):**
```
message
"Message 1 text here"
"Message 2 text here"
"Message 3 text here"
```

---

## Model Information

### CNN Architecture
- **Input Layer**: Text tokenization and sequence padding (max length: 100)
- **Embedding Layer**: Word embeddings for semantic representation
- **Convolutional Layers**: Pattern extraction from text sequences
- **Pooling Layers**: Dimensionality reduction
- **Dense Layers**: Classification with sigmoid activation
- **Output**: Binary classification (spam/ham) with confidence score

### Preprocessing Pipeline
1. Text normalization and cleaning
2. Tokenization using pre-trained tokenizer
3. Sequence padding to fixed length (100 tokens)
4. NumPy array conversion for model input

---

## Evaluation Metrics

The model was trained and evaluated on labeled datasets using:
- **Accuracy**: Overall classification correctness
- **Precision**: Accuracy of spam predictions
- **Recall**: Coverage of actual spam messages
- **F1-Score**: Harmonic mean of precision and recall

All metrics are displayed in real-time on the dashboard and accessible via the `/statistics` API endpoint.

---

## API Documentation

### Prediction Endpoints

#### Analyze Single Message
```http
POST /predict
Content-Type: application/json

{
  "message": "Your message text here"
}

Response:
{
  "prediction": "spam",
  "confidence": 97.5,
  "timestamp": "2025-11-07T13:47:19.485000",
  "message_preview": "Your message text here",
  "processing_time": 0.0234
}
```

#### Batch Analysis
```http
POST /predict/batch
Content-Type: application/json

{
  "messages": ["Message 1", "Message 2", "Message 3"]
}

Response:
{
  "total_processed": 3,
  "processing_time": 0.0567,
  "results": [...]
}
```

#### Get Statistics
```http
GET /statistics

Response:
{
  "accuracy": 0.96,
  "precision": 0.95,
  "recall": 0.94,
  "f1_score": 0.945,
  "total_predictions": 150,
  "spam_count": 75,
  "ham_count": 75,
  "recent_predictions": [...]
}
```

---

## Features in Detail

### Real-Time Analytics
- Live updating statistics dashboard
- Prediction history with timestamps
- Performance metrics visualization
- Confidence distribution analysis

### Dark Mode Support
- Toggle between light and dark themes
- Persistent theme preference
- Optimized for reduced eye strain

### Model Management
- Hot-reload model without server restart
- Clear prediction history
- Health monitoring endpoints

---

## Performance

- **Single Prediction**: ~20-50ms processing time
- **Batch Processing**: Supports up to 100 messages per request
- **Model Load Time**: ~2-3 seconds on startup
- **Frontend Load Time**: <1 second on modern browsers

---

## Future Enhancements

- Multi-language support for international messages
- Model retraining interface with custom datasets
- Email integration for real-time spam filtering
- Export prediction reports (PDF, CSV)
- User authentication and multi-user support
- Advanced filtering and search in prediction history

---

## Troubleshooting

### Backend Issues
- **Model not loading**: Check if `models/` directory contains required files
- **Port already in use**: Change port in uvicorn command
- **Import errors**: Verify all dependencies are installed

### Frontend Issues
- **API connection failed**: Ensure backend is running on port 8000
- **Charts not displaying**: Check browser console for errors
- **Dark mode not working**: Clear browser cache

---

## Summary

This project delivers an **end-to-end spam detection system** that combines the power of deep learning with a modern full-stack web architecture.  
It provides real-time classification, comprehensive analytics, and an intuitive user interface for **identifying and analyzing spam messages** efficiently and accurately.

The system is designed for scalability, maintainability, and ease of use, making it suitable for both educational purposes and production deployments with proper security enhancements.

---

## License

This project is available for educational and non-commercial use.

---

## Contributors

Developed as a comprehensive spam detection solution using state-of-the-art deep learning and modern web technologies.
