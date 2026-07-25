
from django.contrib import admin
from django.urls import path, include
from myapp import views




urlpatterns = [

    path('login_get/', views.login_get),
    path('login_post/', views.login_post),
    path('logout_get/', views.logout_get),
    path('change_password_get/', views.change_password_get),
    path('change_password_post/', views.change_password_post),

    path('and_forget_password/', views.and_forget_password),
    path('and_forget_password_post/', views.and_forget_password_post),

    path('userhome/', views.userhome),
    path('signup_get/', views.signup_get),
    path('signup_post/', views.signup_post),
    path('edit_profile_get/<id>', views.edit_profile_get),
    path('edit_profile_post/', views.edit_profile_post),
    path('view_profile/', views.view_profile),


    path('chat/', views.chat_page, name='chat_page'),
    path('send/', views.send_message, name='send_message'),
    path('messages/', views.get_messages, name='get_messages'),

 
]