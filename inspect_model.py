import pickle
import sklearn

model = pickle.load(open('model.pkl','rb'))
print(type(model))
print(model)
