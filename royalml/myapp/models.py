from django.contrib.auth.models import User
from django.db import models

# Create your models here.


class Users(models.Model):
    name=models.CharField(max_length=50)
    dob=models.DateField()
    gender=models.CharField(max_length=50)
    email=models.CharField(max_length=50)
    phone=models.CharField(max_length=50)
    photo=models.CharField(max_length=500)
    place=models.CharField(max_length=50)
    district=models.CharField(max_length=50)
    state=models.CharField(max_length=50)
    pin=models.CharField(max_length=50)
    USER=models.OneToOneField(User,on_delete=models.CASCADE)