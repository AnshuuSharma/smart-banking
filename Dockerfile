# Python image
FROM python:3.13-slim

# working directory
WORKDIR /app

# Copy  requirements 
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the app code
COPY . .

# Expose port the Flask app runs on
EXPOSE 5000

# Command to run the app
CMD ["python", "app/app.py"]
