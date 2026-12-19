# BikeDemandPrediction
Implement Linear Regression with Numpy from scratch to predict reallife issue
# Bike Demand Prediction using Linear Regression

A machine learning project implementing Linear Regression from scratch using NumPy and real-world bike-sharing data.

## Objectives

- Understand the mathematical foundations of Linear Regression.
- Implement Gradient Descent using NumPy.
- Train and evaluate models on real-world data.
- Compare the implementation against Scikit-learn.
- Deploy the trained model through a REST API.
- Dockerize and publish the application to Docker Hub.

## Dataset

**UCI Bike Sharing Dataset**

Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

The project uses the hourly dataset (`hour.csv`) to predict the total number of bicycle rentals (`cnt`).

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- Scikit-learn (benchmarking only)
- FastAPI (deployment)
- Docker

## Project Structure

- `notebooks/`: Experiments and exploratory analysis.
- `src/`: Reusable model and training implementations.
- `tests/`: Unit tests.
- `data/`: Dataset storage.
- `artifacts/`: Trained model parameters.

## Project Status

- [ ] Data exploration
- [ ] Simple Linear Regression
- [ ] Multiple Linear Regression
- [ ] Model evaluation
- [ ] Scikit-learn benchmarking
- [ ] API development
- [ ] Docker deployment

## License

Apache 2.0
