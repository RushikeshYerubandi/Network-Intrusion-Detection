import streamlit as st
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder, MinMaxScaler


st.title("Network Intrusion Detection System")


uploaded_file = st.file_uploader("Upload Network Traffic Dataset (.txt)")


columns = [
'duration','protocol_type','service','flag',
'src_bytes','dst_bytes','land','wrong_fragment','urgent',
'hot','num_failed_logins','logged_in','num_compromised',
'root_shell','su_attempted','num_root','num_file_creations',
'num_shells','num_access_files','num_outbound_cmds',
'is_host_login','is_guest_login','count','srv_count',
'serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
'same_srv_rate','diff_srv_rate','srv_diff_host_rate',
'dst_host_count','dst_host_srv_count',
'dst_host_same_srv_rate','dst_host_diff_srv_rate',
'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
'dst_host_serror_rate','dst_host_srv_serror_rate',
'dst_host_rerror_rate','dst_host_srv_rerror_rate',
'label','difficulty'
]


class TransformerAutoencoder(nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.embedding = nn.Linear(input_dim,128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(encoder_layer,num_layers=2)

        self.decoder = nn.Sequential(
            nn.Linear(128,256),
            nn.ReLU(),
            nn.Linear(256,input_dim)
        )

    def forward(self,x):

        x = self.embedding(x)

        x = x.unsqueeze(1)

        x = self.encoder(x)

        x = x.squeeze(1)

        x = self.decoder(x)

        return x


class AttackClassifier(nn.Module):

    def __init__(self,input_dim,num_classes):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,num_classes)
        )

    def forward(self,x):

        return self.net(x)



attack_names = {
0:"Normal",
1:"DoS Attack",
2:"Probe Attack",
3:"R2L Attack",
4:"U2R Attack"
}



if uploaded_file is not None:

    data = pd.read_csv(uploaded_file, header=None, names=columns)

    st.subheader("Dataset Preview")
    st.dataframe(data.head())


    cat_cols = ['protocol_type','service','flag']

    for col in cat_cols:

        le = LabelEncoder()

        data[col] = le.fit_transform(data[col])


    data = data.drop(['label','difficulty'],axis=1)


    scaler = MinMaxScaler()

    X = scaler.fit_transform(data)


    X_tensor = torch.tensor(X,dtype=torch.float32)


    input_dim = X_tensor.shape[1]


    autoencoder = TransformerAutoencoder(input_dim)
    autoencoder.load_state_dict(torch.load("stage1_autoencoder.pth"))

    classifier = AttackClassifier(input_dim,5)
    classifier.load_state_dict(torch.load("stage2_classifier.pth"))


    autoencoder.eval()
    classifier.eval()


    with torch.no_grad():

        reconstructed = autoencoder(X_tensor)

        errors = torch.mean((X_tensor - reconstructed)**2,dim=1)


    threshold = torch.quantile(errors,0.90)


    anomaly_predictions = (errors > threshold).int()


    st.subheader("Anomaly Detection Results")

    result_df = pd.DataFrame()
    result_df["Anomaly"] = anomaly_predictions.numpy()

    st.write(result_df)


    attack_indices = anomaly_predictions == 1


    if attack_indices.sum() > 0:

        attack_data = X_tensor[attack_indices]


        with torch.no_grad():

            outputs = classifier(attack_data)

            _,attack_predictions = torch.max(outputs,1)


        attack_labels = [attack_names[int(x)] for x in attack_predictions]


        st.subheader("Attack Type Predictions")

        attack_df = pd.DataFrame()
        attack_df["Attack Type"] = attack_labels

        st.write(attack_df)

    else:

        st.success("No attacks detected in dataset")