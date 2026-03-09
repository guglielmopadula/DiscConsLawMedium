
import torch
import matplotlib.pyplot as plt
# useful imports
from torch import nn
from pina import Condition
from pina.optim import TorchOptimizer
from pina.problem import SpatialProblem, TimeDependentProblem, ParametricProblem, AbstractProblem
from pina.equation import Equation, FixedValue
from pina.model.block import PeriodicBoundaryEmbedding  # The PBC module
from pina.domain import CartesianDomain
from pina import Trainer, Condition
from pina.solver import PINN, SelfAdaptivePINN
from pina.operator import grad, fast_grad, laplacian
from pina.model import FeedForward
from pina.callback import MetricTracker
from pina import LabelTensor
from pina.condition import InputEquationCondition, DataCondition, InputTargetCondition

torch.manual_seed(1)

k=2
N_X=80
N_T=int(k*N_X)
x=torch.linspace(0,2,N_X)
t=torch.linspace(0,1/4,N_T)

x_int=x[1:]
x_bound=x[0].reshape(1)
t_int=t[1:]
t_bound=t[0].reshape(1)


def transport(input_, output_):
    du = grad(output_, input_)
    return 0.01*(du["dudt"] + du["dudx"]*output_["u"])

# define initial condition
def initial_condition(input_,output_):
    return output_["u"]-2*(torch.ones_like(input_["x"])*(input_["x"]<0.75)*(input_["x"]>0.25))

def boundary_condition(input_,output_):
    return output_["u"]-torch.ones_like(input_["t"])

def create_dataset(t,x):
    N_T=len(t)
    N_X=len(x)
    Y, Z = torch.meshgrid(t, x, indexing='ij')
    vec=torch.concatenate((Y.reshape(N_T,N_X,1),Z.reshape(N_T,N_X,1)),axis=2)
    vec=vec.reshape(-1,2)
    return vec

vec_int=create_dataset(t_int,x_int)
vec_int_labeled=LabelTensor(vec_int,["t","x"])


vec_x_0=create_dataset(t_int,x_bound)
vec_x_0_labeled=LabelTensor(vec_x_0,["t","x"])

vec_t_0=create_dataset(t_bound,x_int)
vect_t_0_labeled=LabelTensor(vec_t_0,["t","x"])

vec_all=create_dataset(t,x)
vec_all_labeled=LabelTensor(vec_all,["t","x"])

t_sub=t[::4]
x_sub=x[::4]

vec_all_sub=create_dataset(t,x)
vec_all_sub_labeled=LabelTensor(vec_all_sub,["t","x"])

def true_sol(input_):
    x=input_["x"].tensor.reshape(N_T,N_X)
    t=input_["t"].tensor.reshape(N_T,N_X)
    eps=torch.remainder(x-t,2)
    return 2*(torch.ones_like(eps)*(eps<0.75)*(eps>0.25))


u_sub=LabelTensor(true_sol(vec_all_sub_labeled).reshape(-1,1),"u")





class Burgers1D(TimeDependentProblem, SpatialProblem):

    # assign output/ spatial and temporal variables
    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [0, 1]})
    temporal_domain = CartesianDomain({"t": [0, 1/8]})
    # problem condition statement
    conditions = {
        "phys_cond": InputEquationCondition(vec_int_labeled, equation=Equation(transport)),
        #"x_0": InputEquationCondition(vec_x_0_labeled,equation=Equation(boundary_condition)),
        "t_0": InputEquationCondition(vect_t_0_labeled,equation=Equation(initial_condition)),
        "guidance": InputTargetCondition(vec_all_sub_labeled,u_sub)
    }


problem=Burgers1D()

class HardMLP(torch.nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5,5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, output_dim),
        )

    # here in the foward we implement the hard constraints
    def forward(self, input_):
        x=input_["x"]
        x=torch.remainder(x,torch.tensor(2))
        t=input_["t"]
        miao=LabelTensor((torch.concatenate((x.reshape(-1,1).tensor,t.reshape(-1,1).tensor),dim=1)),labels=["q","t"])
        return self.layers(miao)#+boundary_condition(input_)

'''
model = FeedForward(
    layers=[100, 100, 100, 100],
    func=torch.nn.Tanh,
    output_dimensions=len(problem.output_variables),
    input_dimensions=len(problem.input_variables),
)
'''
model=HardMLP(2,1)


pinn = SelfAdaptivePINN(problem, model, optimizer_model=TorchOptimizer(torch.optim.RAdam, lr=0.01))

trainer = Trainer(
    solver=pinn,  # The PINN solver to be used for training
    max_epochs=5000,  # Maximum number of training epochs
    logger=False,  # Enables logging (default logger is CSVLogger)
    callbacks=[MetricTracker()],  # Tracks training metrics using MetricTracker
    accelerator="cpu",  # Specifies the computing device ("cpu", "gpu", ...)
    train_size=1.0,  # Fraction of the dataset used for training (100%)
    val_size=0.0,  # Fraction of the dataset used for validation (0%)
    enable_model_summary=False,  # Disables model summary printing
)
trainer.train()

losses=trainer.callbacks[0].metrics


vec_all_labeled.requires_grad=True

rec=pinn(vec_all_labeled)



true=true_sol(vec_all_labeled).detach().numpy()
rec=rec.detach().numpy()


fig,ax=plt.subplots(1,2)

ax[0].plot(x,rec.reshape(N_T,N_X)[N_T-1],label="pinn sol")
ax[0].plot(x,true.reshape(N_T,N_X)[N_T-1],label="true")
ax[0].legend()
ax[1].plot(losses["train_loss"],label="train loss")
ax[1].legend()
fig.savefig("soft_burgers_data_guidance.png")

