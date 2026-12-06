import pymongo
from pymongo import MongoClient
from module import *
from sklearn.manifold import TSNE
from matplotlib import cm
import matplotlib.pyplot as plt
from prettytable import PrettyTable



def create_path(path):
    if not os.path.exists(path):
        os.makedirs(path)

class Mongo(object):
    def __init__(self):
        self.client = MongoClient('172.29.5.27', 27017)
        self.mongo_auth = self.client.admin
        self.mongo_auth.authenticate('admin', 'passwd')

    def get_database(self, db):
        return self.client[db]

    def get_collection(self, db, col):
        db = self.get_database(db)
        return db[col]

    def get_client(self):
        return self.client

    @staticmethod
    def get_df(data_obj):
        return pd.DataFrame(list(data_obj.find()))


class layerActivation(object):
    features = None

    def __init__(self, model, layer_num):
        self.hook = model[layer_num].register_forward_hook(self.hookfn)

    def hookfn(self, model, input, output):
        self.features = output

    def remove(self):
        self.hook.remove()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def update_model(model_1, model_2):
    model_dict = model_1.state_dict()
    state_dict = model_2.state_dict()
    state_dict = {k: v for k, v in state_dict.items() if
                  (k in model_dict.keys()) and (np.shape(model_dict[k]) == np.shape(v))}
    model_dict.update(state_dict)
    model_1.load_state_dict(model_dict)
    return model_1


def load_model(model_s, state):
    model_dict = model_s.state_dict()
    state_dict = torch.load(state)
    state_dict = {k: v for k, v in state_dict.items() if
                  (k in model_dict.keys()) and (np.shape(model_dict[k]) == np.shape(v))}
    model_dict.update(state_dict)
    model_s.load_state_dict(model_dict)
    return model_s


def fuzziness(param_ls):
    rho = 1 / (1 + np.abs(param_ls))
    fzi = rho * np.log(rho + 1e-10) + (1 - rho) * np.log((1 - rho) + 1e-10)
    return - np.mean(fzi)


# print training log and save into logFiles
def print_log(log_info, log_path, console=True):
    # print info onto the console
    if console:
        print(log_info)
    # write logs into files
    with open(log_path, 'a+') as f:
        f.write(log_info + '\n')


class ConfusionMatrix(object):

    def __init__(self, num_classes: int, labels: list):
        self.matrix = np.zeros((num_classes, num_classes))
        self.num_classes = num_classes
        self.labels = labels

    def update(self, preds, labels):
        for p, t in zip(preds, labels):
            self.matrix[p, t] += 1

    def summary(self):
        # calculate accuracy
        sum_TP = 0
        n = np.sum(self.matrix)
        for i in range(self.num_classes):
            sum_TP += self.matrix[i, i]
        acc = sum_TP / n
        print("the model accuracy is ", acc)

        # kappa
        sum_po = 0
        sum_pe = 0
        for i in range(len(self.matrix[0])):
            sum_po += self.matrix[i][i]
            row = np.sum(self.matrix[i, :])
            col = np.sum(self.matrix[:, i])
            sum_pe += row * col
        po = sum_po / n
        pe = sum_pe / (n * n)
        # print(po, pe)
        kappa = round((po - pe) / (1 - pe), 3)
        # print("the model kappa is ", kappa)

        # precision, recall, specificity
        table = PrettyTable()
        table.field_names = ["", "Precision", "Recall", "Specificity"]
        for i in range(self.num_classes):
            TP = self.matrix[i, i]
            FP = np.sum(self.matrix[i, :]) - TP
            FN = np.sum(self.matrix[:, i]) - TP
            TN = np.sum(self.matrix) - TP - FP - FN

            Precision = round(TP / (TP + FP), 3) if TP + FP != 0 else 0.
            Recall = round(TP / (TP + FN), 3) if TP + FN != 0 else 0.
            Specificity = round(TN / (TN + FP), 3) if TN + FP != 0 else 0.

            table.add_row([self.labels[i], Precision, Recall, Specificity])
        print(table)
        return str(acc)

    def plot(self, xlabel_name='True Labels', ylabel_name='Predicted Labels'):  # 绘制混淆矩阵
        matrix = self.matrix
        print(matrix)
        plt.imshow(matrix, cmap=plt.cm.Blues)

        plt.xticks(range(self.num_classes), self.labels, rotation=45)
        plt.yticks(range(self.num_classes), self.labels)
        plt.colorbar()
        plt.xlabel(xlabel_name)
        plt.ylabel(ylabel_name)
        plt.title('Confusion matrix (acc=' + self.summary() + ')')

        thresh = matrix.max() / 2
        for x in range(self.num_classes):
            for y in range(self.num_classes):
                info = int(matrix[y, x])
                plt.text(x, y, info,
                         verticalalignment='center',
                         horizontalalignment='center',
                         color="white" if info > thresh else "black")
        plt.tight_layout()
        plt.show()


# draw embedding with t-sne
def t_sne(embedding):
    tsne = TSNE(2, verbose=1)
    tsne_proj = tsne.fit_transform(embedding)
    # Plot those points as a scatter plot and label them based on the pred labels
    cmap = cm.get_cmap('tab20')
    fig, ax = plt.subplots(figsize=(8, 8))
    num_categories = 10
    for lab in range(num_categories):
        # indices = test_predictions == lab
        ax.scatter(tsne_proj[lab, 0], tsne_proj[lab, 1], c=np.array(cmap(lab)).reshape(1, 4), label=lab, alpha=0.5)
    ax.legend(fontsize='large', markerscale=2)
    plt.show()


def compute_fuzz(model, f=None, if_to_f=False):

    fuzz_dict = {}
    for i, (name, param) in enumerate(model.named_parameters()):
        if 'weight' in name:
            param = param.detach().cpu().numpy()
            param = param.reshape(1, -1)
            fuzz = utils.fuzziness(param)

            fuzz_dict[name] = fuzz

            if if_to_f:
                print_log("\nThe fuzziness of {} = {:.4f}".format(name, fuzz), f)
    return fuzz_dict


# print training log and save into logFiles
def print_log(log_info, log_path, console=True):
    # print info onto the console
    if console:
        print(log_info)
    # write logs into files
    with open(log_path, 'a+') as f:
        f.write(log_info + '\n')


if __name__ == '__main__':
    embedding_matrix = torch.rand((100, 512))
    t_sne(embedding_matrix)    
    

