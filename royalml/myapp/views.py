import datetime
import smtplib
import json

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required

from django.contrib.auth.models import User, Group
from django.core.files.storage import FileSystemStorage
from django.http import JsonResponse
from django.shortcuts import render, redirect


# Create your views here.
from myapp.chat import abcdmain
from myapp.chatnew import executecode
from myapp.mllm.model import TransformerLM
from myapp.models import Users


def login_get(request):
    return render(request,'login.html')

def login_post(request):
    username=request.POST['username']
    password=request.POST['password']
    user = authenticate(request, username=username, password=password)
    if not user is None:
        login(request, user)
        if user.groups.filter(name="users").exists():
            return redirect('/myapp/userhome/')
        else:
            return redirect('/myapp/login_get/')
    else:
        return render(request, 'login.html')


def and_forget_password(request):
    return render(request, 'forgottenpassword.html')

def and_forget_password_post(request):
    email = request.POST['textfield']

    user = User.objects.get(username=email)
    print(user)
    if user is None:
        messages.warning(request,'Email doest not exists')
        return redirect('/myapp/login_get/')
    import random
    psw = random.randint(1000, 9999)

    user.set_password(str(psw))
    user.save()

    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()
    server.login("trainingstarted@gmail.com", "nlxasujxgazlbmgz")  # App Password

    subject = "Password Reset - Construction App"
    body = "Your new password is: " + str(psw)
    msg = f"Subject: {subject}\n\n{body}"

    server.sendmail("trainingstarted@gmail.com", email, msg)
    server.quit()

    messages.success(request,'Password Send successfully')
    return redirect('/myapp/login_get/')

def logout_get(request):
    logout(request)
    return redirect('/myapp/login_get/')

def userhome(request):
    return render(request, 'userhome.html')


def signup_get(request):
    return render(request,'signup.html')

def signup_post(request):
    name=request.POST['name']
    email=request.POST['email']
    phone=request.POST['phone']
    dob=request.POST['dob']
    gender=request.POST['gender']
    place=request.POST['place']
    district=request.POST['district']
    state=request.POST['state']
    pin=request.POST['pincode']
    password=request.POST['password']
    confirm_password=request.POST['confirm_password']
    photo=request.FILES['photo']

    if password!=confirm_password:
        messages.error(request,"Password doesn't match")
        return render(request,'signup.html')

    fs = FileSystemStorage()
    date = datetime.datetime.now().strftime("%d-%M-%Y-%H-%M-%S") + '.jpg'
    fs.save(date, photo)
    path = fs.url(date)

    user = User.objects.create_user(username=email, password=password)
    user_group = Group.objects.get(name="users")
    user.groups.add(user_group)
    user.save()

    d=Users()
    d.name=name
    d.email=email
    d.dob=dob
    d.gender=gender
    d.place=place
    d.district=district
    d.phone=phone
    d.state=state
    d.photo=path
    d.pin=pin
    d.USER=user
    d.save()

    return redirect('/myapp/login_get/')

@login_required(login_url='/myapp/login_get/')
def edit_profile_get(request,id):
    data1=Users.objects.get(id=id)
    return render(request,'edit_profile.html',{'d':data1})

def edit_profile_post(request):
    name = request.POST['name']
    email = request.POST['email']
    phone = request.POST['phone']
    dob = request.POST['dob']
    gender = request.POST['gender']
    place = request.POST['place']
    district = request.POST['district']
    state = request.POST['state']
    pin = request.POST['pincode']
    id = request.POST['id']

    user=User.objects.get(id=request.user.id)
    user.username=email
    user.save()

    d = Users.objects.get(id=id)

    if 'photo' in request.FILES:
        photo = request.FILES['photo']
        fs = FileSystemStorage()
        date = datetime.datetime.now().strftime("%d-%M-%Y-%H-%M-%S") + '.jpg'
        fs.save(date, photo)
        path = fs.url(date)
        d.photo = path
        d.save()



    d.name = name
    d.email = email
    d.dob = dob
    d.gender = gender
    d.place = place
    d.district = district
    d.phone = phone
    d.state = state
    d.pin = pin
    d.save()

    return redirect('/myapp/view_profile/#a')



@login_required(login_url='/myapp/login_get/')
def change_password_get(request):
    return render(request,'change_password.html')

def change_password_post(request):
    current_password=request.POST['current_password']
    new_password=request.POST['new_password']
    confirm_password=request.POST['confirm_password']
    d=request.user
    if not d.check_password(current_password):
        return redirect('/myapp/change_password_get/#a')
    if new_password!=confirm_password:
        return redirect('/myapp/change_password_get/#a')
    d.set_password(new_password)
    d.save()
    return redirect('/myapp/login_get/')


def view_profile(request):
    data=Users.objects.get(USER=request.user)
    return render(request,'view_profile.html',{'user':data})

def chat_page(request):
    return render(request, 'chat.html')

def send_message(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        message = data.get('message', '')
        user = request.user.username

        d.append({'user': user, 'message': message, 'timestamp': 'Just now', 'is_bot': 'yes'})
       
        # import torch
        # import sentencepiece as spm
        # # from model import TransformerLM

        # device = torch.device("cpu")

        # sp = spm.SentencePieceProcessor()
        # sp.load("D:\\royalml\\malayalam.model")

        # print("1")

        # vocab_size = sp.get_piece_size()
        # model = TransformerLM(vocab_size).to(device)
        # model.load_state_dict(torch.load("D:\\royalml\\myapp\\mllm\\malayalam_qa_model.pth"))
        # model.eval()

        # def generate_answer(question, max_len=50):
        #     tokens = sp.encode(question)
        #     input_seq = torch.tensor(tokens).unsqueeze(1).to(device)

        #     for _ in range(max_len):
        #         output = model(input_seq)
        #         next_token = torch.argmax(output[-1]).item()
        #         tokens.append(next_token)
                
        #         if next_token == sp.eos_id():
        #             break
                    
        #         input_seq = torch.tensor(tokens).unsqueeze(1).to(device)

        #     return sp.decode(tokens)

        # a=generate_answer(message)
        # print("ഉത്തരം:", generate_answer(message))
     

        # ###########################

        # import numpy as np
        # import faiss
        # from sentence_transformers import SentenceTransformer

        # model = SentenceTransformer("sentence-transformers/LaBSE")

        # index = faiss.read_index("D:\\royalml\\qa_index.faiss")

        # questions = np.load("D:\\royalml\\questions.npy", allow_pickle=True)
        # answers = np.load("answers.npy", allow_pickle=True)

        # def ask_question(query):

        #     query_embedding = model.encode([query])

        #     D, I = index.search(query_embedding, k=1)

        #     best_match = I[0][0]

        #     return answers[best_match]


        
        q = message

        ans = abcdmain(q)
        ans1=executecode(q)
       
        d.append({'user': "bot", 'message': ans1, 'timestamp': 'Just now', 'is_bot': "no"})



        print("ഉത്തരം:", ans1)


        #############################


        
        response_data = {
            'status': 'success',
            'message': ans1,
            'user': user,
            'timestamp': 'Just now'  # You can add actual timestamp
        }
        return JsonResponse(response_data)

    else:
        user = request.user.username
        message = "Invalid request method."
        response_data = {
            'status': 'success',
            'message': message,
            'user': user,
            'timestamp': 'Just now'  # You can add actual timestamp
        }
    
    return JsonResponse({'status': 'error'}, status=400)

d=[]
def get_messages(request):
    # Here you would fetch messages from database
    # For demo, returning sample messages
    # messages = [
    #     {'user': 'System', 'message': 'Welcome to chat!', 'timestamp': 'Just now', 'is_bot': True},
    #     {'user': 'Likhil', 'message': 'Welcome to chat!', 'timestamp': 'Just now', 'is_bot': False},
    # ]
    return JsonResponse({'messages': d})