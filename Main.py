import os
from flask import Flask, render_template, request, redirect, Response
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.models import Sequential
from keras.layers.core import Dense,Activation,Dropout, Flatten
import seaborn as sns
import os
import cv2
from keras.layers import Convolution2D
from keras.layers import MaxPooling2D
import pickle
from keras.models import model_from_json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')
global X_train,X_test,y_train,y_test
global targets
import joblib
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error

import tempfile
from io import BytesIO
import base64

path = r"Dataset"
model_folder = "model"



app = Flask(__name__)
app.secret_key = 'dropboxapp1234'
global classifier
from sklearn.naive_bayes import GaussianNB

@app.route("/Dataset", methods=['GET', 'POST'])
def Dataset():
    global categories
    content = ""

    if request.method == 'POST':
        folder_path = request.form.get('folder_path')  # Get the selected folder path

        if folder_path and os.path.isdir(folder_path):  # Ensure it's a valid folder
            try:
                # Get subfolder names (not files)
                subfolders = [f.name for f in os.scandir(folder_path) if f.is_dir()]
                categories = subfolders
                if not subfolders:
                    content = "No subfolders found in the selected directory."
                else:
                    content = '<table border="1" align="center">'
                    content += '<tr><th>Subfolders</th></tr>'
                    for subfolder in subfolders:
                        content += f'<tr><td>{subfolder}</td></tr>'
                    content += '</table>'
            except Exception as e:
                content = f"Error processing folder: {e}"
        else:
            content = "Invalid folder path. Please select a valid directory."

    return render_template("AdminScreen.html", page='Dataset', content=content)
    
@app.route("/Preprocessing")
def Preprocessing():
    global categories,X, Y
    
    X_file = os.path.join(model_folder, "X.npy")
    Y_file = os.path.join(model_folder, "Y.npy")

    if os.path.exists(X_file) and os.path.exists(Y_file):
        X = np.load(X_file)
        Y = np.load(Y_file)
        print("Loaded preprocessed dataset.")
    else:
        X, Y = [], []
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    category = os.path.basename(root)
                    img_path = os.path.join(root, file)
                    img = cv2.imread(img_path)
                    img_resized = cv2.resize(img, (64, 64))
                    X.append(img_resized)
                    Y.append(categories.index(category))

        X = np.asarray(X, dtype='float32') / 255.0
        Y = to_categorical(np.asarray(Y), num_classes=len(categories))

        np.save(X_file, X)
        np.save(Y_file, Y)
        print("Saved preprocessed dataset.")
        
    content = '<table border="1" align="center">'
    content += '<tr><th>Dataset Shape</th><th>Values</th></tr>'
    content += f'<tr><td>X Shape</td><td>{X.shape}</td></tr>'
    content += f'<tr><td>Y Shape</td><td>{Y.shape}</td></tr>'
    content += '</table>'
    content += '<br/>'




    return render_template("AdminScreen.html", page='Feature_Analysis', content=content)

@app.route("/RFC")
def RFC():
    global X, Y,categories
    model_path = "model/RFC_model.pkl"
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y.argmax(axis=1), test_size=0.2, random_state=42)

    # Check if model file already exists
    if os.path.exists(model_path):
        # Load existing model
        clf = joblib.load(model_path)
    else:
        # Train new model
        clf = RandomForestClassifier()
        clf.fit(X_train.reshape(X_train.shape[0], -1), Y_train)
        
        # Save model
        joblib.dump(clf, model_path)

    # Make predictions
    predictions = clf.predict(X_test.reshape(X_test.shape[0], -1))
    metrics_table, report_table, plot_url = calculateMetrics(categories,"Existing RFC", Y_test, predictions)

    return render_template("AdminScreen.html", page='TrainML', content=metrics_table, report=report_table, plot_url=plot_url)

class SimpleSSO:
    def __init__(self, n_agents, n_iter, bounds, objective_function):
        self.n_agents = n_agents
        self.n_iter = n_iter
        self.bounds = bounds
        self.obj_func = objective_function

    def optimize(self):
        # Randomly initialize agents within bounds
        agents = np.random.randint(self.bounds[0], self.bounds[1] + 1, self.n_agents)
        best_solution = None
        best_score = float('inf')

        for _ in range(self.n_iter):
            for agent in agents:
                fitness = self.obj_func(agent)
                if fitness < best_score:
                    best_score = fitness
                    best_solution = agent

        return best_solution, best_score


# PCA objective function
def pca_objective_function(n_components, data):
    # Ensure n_components is within valid bounds
    n_samples, n_features = data.shape
    n_components = min(n_components, n_samples, n_features)  # Ensure it's within bounds

    if n_components < 1:
        return float('inf')

    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(data)
    reconstructed = pca.inverse_transform(reduced)
    return mean_squared_error(data, reconstructed)

    
@app.route("/Feature_Analysis")
def Feature_Analysis():
    global categories,X, Y

    X_flat = X.reshape(X.shape[0], -1)
    
    sso = SimpleSSO(n_agents=10, n_iter=3, bounds=(1, min(X_flat.shape[0], X_flat.shape[1])),objective_function=lambda n: pca_objective_function(n, X_flat))
    optimal_components, _ = sso.optimize()

    pca = PCA(n_components=optimal_components)
    X_reduced = pca.fit_transform(X_flat)

    content = '<table border="1" align="center">'
    content += '<tr><th>Dataset Features</th><th>Feature Size</th></tr>'
    content += f'<tr><td>Original Features</td><td>{X_flat.shape}</td></tr>'
    content += f'<tr><td>SSO Reduced Features</td><td>{X_reduced.shape}</td></tr>'
    content += '</table>'



    return render_template("AdminScreen.html", page='Preprocessing',content=content)
 
def calculateMetrics(categories,algorithm, testY, predict):
    labels = categories
    # Calculate metrics


    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100
    conf_matrix = confusion_matrix(testY, predict)
    report = classification_report(testY, predict, target_names=labels, output_dict=True)

    # Calculate sensitivity and specificity
    se = conf_matrix[0,0] / (conf_matrix[0,0] + conf_matrix[0,1])
    sp = conf_matrix[1,1] / (conf_matrix[1,0] + conf_matrix[1,1])
    se = se * 100
    sp = sp * 100

    # Prepare metrics table
    metrics_table = f"""
    <table border="1" align="center">
        <tr>
            <th>Method</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F-Score</th>
            <th>Sensitivity</th>
            <th>Specificity</th>
        </tr>
        <tr>
            <td>{algorithm}</td>
            <td>{a:.2f}</td>
            <td>{p:.2f}</td>
            <td>{r:.2f}</td>
            <td>{f:.2f}</td>
            <td>{se:.2f}</td>
            <td>{sp:.2f}</td>
        </tr>
    </table>
    """

    # Convert classification report to DataFrame
    report_df = pd.DataFrame(report).transpose()
    report_table = report_df.to_html(border=1, index=True, justify='center')

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(conf_matrix, xticklabels=labels, yticklabels=labels, annot=True, cmap="viridis", fmt="g", ax=ax)
    ax.set_title(f"{algorithm} Confusion Matrix")
    ax.set_ylim([0, len(labels)])

    # Save plots to HTML-friendly format
    img = BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()



    return metrics_table, report_table, plot_url
    
@app.route("/TrainML")
def TrainML():

    global categories,X, Y,model
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    Model_file = os.path.join(model_folder, "DLmodel.json")
    Model_weights = os.path.join(model_folder, "DLmodel_weights.h5")

    if os.path.exists(Model_file):
        with open(Model_file, "r") as json_file:
            loaded_model_json = json_file.read()
        model = model_from_json(loaded_model_json)
        model.load_weights(Model_weights)
        print(model.summary())
    else:
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(256, activation='relu'),
            Dense(len(Y[0]), activation='softmax')  # Adjust output layer based on classes
        ])

        model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
        print(model.summary())

        history = model.fit(X_train, Y_train, batch_size=16, epochs=10, validation_data=(X_test, Y_test), shuffle=True, verbose=2)

        model_json = model.to_json()
        with open(Model_file, "w") as json_file:
            json_file.write(model_json)
        model.save_weights(Model_weights)

        with open(os.path.join(model_folder, "history.pkl"), 'wb') as f:
            pickle.dump(history.history, f)

    # Make predictions
    Y_test = Y_test.argmax(axis=1)
    predictions = model.predict(X_test).argmax(axis=1)
    
        
    metrics_table, report_table, plot_url = calculateMetrics(categories,"Proposed Model", Y_test, predictions)

    return render_template("AdminScreen.html", page='TrainML', content=metrics_table, report=report_table, plot_url=plot_url)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER



@app.route("/Predict", methods=["POST"])
def PredictAction():
    output_name = ""
    img_path = ""
    categories = ['Fatty Liver','Hepatocellular Carcinoma','Liver Cirrhosis']
    if "image" not in request.files:
        return render_template("Predict.html", error="No file uploaded!")

    file = request.files["image"]
    if file.filename == "":
        return render_template("Predict.html", error="Please select an image.")

    if file:
        # Save uploaded image
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(img_path)

        # Read & process image
        img = cv2.imread(img_path)
        img_resized = cv2.resize(img, (64, 64))  # Resize the image to match the model's input shape
        img_array = np.array(img_resized).reshape(1, 64, 64, 3).astype('float32') / 255  # Normalize and 
        
        Model_file = os.path.join(model_folder, "DLmodel.json")
        Model_weights = os.path.join(model_folder, "DLmodel_weights.h5")

        with open(Model_file, "r") as json_file:
            loaded_model_json = json_file.read()
        model = model_from_json(loaded_model_json)
        model.load_weights(Model_weights)
        print(model.summary())
        
        # Predict
        pred_probability = model.predict(img_array)
        pred_number = np.argmax(pred_probability)
        output_name = categories[pred_number]

        # Convert image to base64 for displaying
        with open(img_path, "rb") as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode("utf-8")

        return render_template("Predict.html", error=output_name, image_data=img_base64)



@app.route("/index")
def index():
    return render_template("index.html")

@app.route("/User_Signup")
def User_Signup():
    return render_template("User_Signup.html")

@app.route('/UserSignupAction', methods =['GET', 'POST'])
def UserSignupAction():
    if request.method == 'POST':
        username = request.form['t1']
        password = request.form['t2']
        contact = request.form['t3']
        email = request.form['t4']
        address = request.form['t5']
        users = []
        option = 0
        if os.path.exists('static/user.db'):
            with open('static/user.db', 'rb') as file:
                users = pickle.load(file)
            file.close()
        else:
            users.append(username+","+password+","+contact+","+email+","+address)
            with open('static/user.db', 'wb') as file:
                pickle.dump(users, file)
            file.close()
            option = 1
        if option == 0:
            for i in range(len(users)):
                arr = users[i].split(",")
                if arr[0] == username:
                    option = 2
                    break
        if option == 0 or option == 1:
            users.append(username+","+password+","+contact+","+email+","+address)
            with open('static/user.db', 'wb') as file:
                pickle.dump(users, file)
            file.close()
            return render_template("User_Signup.html",error='USer Signup process completed')
        else:
            return render_template("User_Signup.html",error=username+' username already exists')

@app.route("/User_Login")
def User_Login():
    return render_template("User_Login.html")

@app.route('/UserLogin', methods =['GET', 'POST'])
def UserLogin():
    if request.method == 'POST':
        username = request.form['t1']
        password = request.form['t2']
        users = []
        option = 0
        if os.path.exists('static/user.db'):
            with open('static/user.db', 'rb') as file:
                users = pickle.load(file)
            file.close()
        
        if option == 0:
            for i in range(len(users)):
                arr = users[i].split(",")
                if arr[0] == username and arr[1] == password:
                    option = 2
                    break
        if option == 2:
            return render_template("Predict.html")
        else:
            return render_template("User_Login.html",error='Invalid User Login')

@app.route("/Admin_Signup")
def Admin_Signup():
    return render_template("Admin_Signup.html")

@app.route('/AdminSignupAction', methods =['GET', 'POST'])
def AdminSignupAction():
    if request.method == 'POST':
        username = request.form['t1']
        password = request.form['t2']
        contact = request.form['t3']
        email = request.form['t4']
        address = request.form['t5']
        doctor_id = request.form['t6']
        users = []
        option = 0
        if os.path.exists('static/Admin.db'):
            with open('static/Admin.db', 'rb') as file:
                users = pickle.load(file)
            file.close()
        else:
            users.append(username+","+password+","+contact+","+email+","+address+","+doctor_id)
            with open('static/Admin.db', 'wb') as file:
                pickle.dump(users, file)
            file.close()
            option = 1
        if option == 0:
            for i in range(len(users)):
                arr = users[i].split(",")
                if arr[0] == username:
                    option = 2
                    break
        if option == 0 or option == 1:
            users.append(username+","+password+","+contact+","+email+","+address)
            with open('static/Admin.db', 'wb') as file:
                pickle.dump(users, file)
            file.close()
            return render_template("Admin_Signup.html",error='Admin Signup process completed')
        else:
            return render_template("Admin_Signup.html",error=username+' Admin already exists')


@app.route("/Admin_Login")
def Admin_Login():
    return render_template("Admin_Login.html")

@app.route('/AdminLogin', methods =['GET', 'POST'])
def AdminLogin():
    if request.method == 'POST':
        username = request.form['t1']
        password = request.form['t2']
        users = []
        option = 0
        if os.path.exists('static/Admin.db'):
            with open('static/Admin.db', 'rb') as file:
                users = pickle.load(file)
            file.close()
        
        if option == 0:
            for i in range(len(users)):
                arr = users[i].split(",")
                if arr[0] == username and arr[1] == password:
                    option = 2
                    break
        if option == 2:
            return render_template("AdminScreen.html",error='Welcome '+username)
        else:
            return render_template("Admin_Login.html",error='Invalid User Login')



@app.route('/')
def home():
    # This route will render index.html when the base URL is accessed
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)