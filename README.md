# Food Search System
This repository contains a Streamlit application that allows users to search for food items based on their descriptions, ingredients, cuisine type, and calorie content. The application uses OpenAI's GPT-4o-mini model for natural language processing and a vector database for efficient similarity search.
## Setup Instructions
1. **Clone the Repository**:
   ```bash
   git clone        
    ```
2. **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3. **Run the Application**:
    ```bash
    streamlit run src/app/main.py
    ```

## Data
The application uses a dataset of food items stored in `src`. Each food item includes a description, ingredients, cuisine type, and calorie content. The dataset is indexed in a vector database for efficient similarity search.

Here are 2 screentshots of the application in action:
![Screenshot 1](screenshot1.png)
![Screenshot 2](screenshot2.png)

The structure of the repository is as follows:
```Food-Search/
├── src/
│   ├── app/    
│   │   └── main.py
│   ├── scripts/
│   │   ├── constants.py    
│   │   ├── pages_advanced.py   
│   │   ├── pages_basic.py
│   │   ├── pages_comparison.py 
│   │   ├── pages_enhanced.py
│   │   ├── pages_rag_chat.py
│   │   ├── rag_helpers.py
│   │   ├── shared_functions.py
│   │   └── ui_helpers.py   
├── README.md   
├── requirements.txt