import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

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

train = pd.read_csv("dataset/KDDTrain+.txt", header=None, names=columns)
test = pd.read_csv("dataset/KDDTest+.txt", header=None, names=columns)

print("Train shape:", train.shape)
print("Test shape:", test.shape)

train['binary_label'] = train['label'].apply(lambda x:0 if x=='normal' else 1)
test['binary_label'] = test['label'].apply(lambda x:0 if x=='normal' else 1)

cat_cols=['protocol_type','service','flag']

for col in cat_cols:
    le=LabelEncoder()
    train[col]=le.fit_transform(train[col])
    test[col]=le.transform(test[col])

X_train=train.drop(['label','binary_label','difficulty'],axis=1)
X_test=test.drop(['label','binary_label','difficulty'],axis=1)

y_train=train['binary_label']
y_test=test['binary_label']

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

X_train_tensor=torch.tensor(X_train,dtype=torch.float32)
X_test_tensor=torch.tensor(X_test,dtype=torch.float32)

y_train_tensor=torch.tensor(y_train.values)
y_test_tensor=torch.tensor(y_test.values)

class TransformerAutoencoder(nn.Module):

    def __init__(self,input_dim):
        super().__init__()

        self.embedding=nn.Linear(input_dim,128)

        encoder_layer=nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=256,
            batch_first=True
        )

        self.encoder=nn.TransformerEncoder(encoder_layer,num_layers=2)

        self.decoder=nn.Sequential(
            nn.Linear(128,256),
            nn.ReLU(),
            nn.Linear(256,input_dim)
        )

    def forward(self,x):
        x=self.embedding(x)
        x=x.unsqueeze(1)
        x=self.encoder(x)
        x=x.squeeze(1)
        x=self.decoder(x)
        return x

model=TransformerAutoencoder(X_train_tensor.shape[1])

criterion=nn.MSELoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

normal_indices=(y_train_tensor==0)
X_normal=X_train_tensor[normal_indices]

loss_list=[]

epochs=50

for epoch in range(epochs):

    outputs=model(X_normal)
    loss=criterion(outputs,X_normal)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_list.append(loss.item())

    print("Epoch:",epoch+1,"Loss:",loss.item())

model.eval()

with torch.no_grad():
    train_reconstructed=model(X_normal)
    train_errors=torch.mean((X_normal-train_reconstructed)**2,dim=1)

threshold=torch.mean(train_errors)+3*torch.std(train_errors)

with torch.no_grad():
    reconstructed=model(X_test_tensor)
    errors=torch.mean((X_test_tensor-reconstructed)**2,dim=1)

predictions=(errors>threshold).int()

accuracy_stage1 = accuracy_score(y_test_tensor.numpy(), predictions.numpy())

print("\nStage 1 Accuracy (Normal vs Attack Detection):", accuracy_stage1 * 100, "%")

print("\nClassification Report:\n")
print(classification_report(y_test_tensor.numpy(),predictions.numpy()))

cm=confusion_matrix(y_test_tensor.numpy(),predictions.numpy())

print("\nConfusion Matrix:\n",cm)

plt.figure()
sns.heatmap(cm,annot=True,fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure()
plt.plot(loss_list)
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

attack_map={
'normal':'normal',
'neptune':'dos','smurf':'dos','back':'dos','teardrop':'dos','pod':'dos','land':'dos',
'satan':'probe','ipsweep':'probe','portsweep':'probe','nmap':'probe',
'guess_passwd':'r2l','ftp_write':'r2l','imap':'r2l','phf':'r2l','multihop':'r2l',
'warezmaster':'r2l','warezclient':'r2l','spy':'r2l',
'buffer_overflow':'u2r','loadmodule':'u2r','rootkit':'u2r','perl':'u2r'
}

train['attack_class']=train['label'].map(attack_map).fillna('dos')
test['attack_class']=test['label'].map(attack_map).fillna('dos')

attack_encoder=LabelEncoder()

train['attack_class']=attack_encoder.fit_transform(train['attack_class'])
test['attack_class']=attack_encoder.transform(test['attack_class'])

attack_indices=(y_train_tensor==1)

X_attack=X_train_tensor[attack_indices]

y_attack=torch.tensor(train.loc[attack_indices.numpy(),'attack_class'].values)

class AttackClassifier(nn.Module):

    def __init__(self,input_dim,num_classes):
        super().__init__()

        self.net=nn.Sequential(
            nn.Linear(input_dim,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,num_classes)
        )

    def forward(self,x):
        return self.net(x)

classifier=AttackClassifier(X_train_tensor.shape[1],5)

criterion2=nn.CrossEntropyLoss()
optimizer2=optim.Adam(classifier.parameters(),lr=0.001)

for epoch in range(20):

    outputs=classifier(X_attack)
    loss=criterion2(outputs,y_attack)

    optimizer2.zero_grad()
    loss.backward()
    optimizer2.step()

    print("Stage2 Epoch:",epoch+1,"Loss:",loss.item())

with torch.no_grad():
    outputs=classifier(X_attack)
    _,attack_predictions=torch.max(outputs,1)

accuracy_stage2 = accuracy_score(y_attack.numpy(), attack_predictions.numpy())

print("\nStage 2 Accuracy (Attack Classification):", accuracy_stage2 * 100, "%")

torch.save(model.state_dict(),"stage1_autoencoder.pth")
torch.save(classifier.state_dict(),"stage2_classifier.pth")
