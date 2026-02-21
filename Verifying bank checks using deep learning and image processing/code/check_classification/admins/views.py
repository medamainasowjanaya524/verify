from django.shortcuts import render
from django.contrib import messages
from users.models import UserRegistrationModel
import pandas as pd
from django.utils.safestring import mark_safe


# Create your views here.

def AdminLoginCheck(request):
    if request.method == 'POST':
        usrid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("User ID is = ", usrid)
        if usrid == 'admin' and pswd == 'admin':
            return render(request, 'admins/AdminHome.html')
        elif usrid == 'Admin' and pswd == 'Admin':
            return render(request, 'admins/AdminHome.html')
        else:
            messages.success(request, 'Please Check Your Login Details')
    return render(request, 'AdminLogin.html', {})


def ViewRegisteredUsers(request):
    users = UserRegistrationModel.objects.all()
    if users.exists():
        user_list = []
        for ur in users:
            action_btn = ""
            if ur.status != 'activated':
                action_btn = f'<a href="/AdminActivaUsers/?uid={ur.id}" class="btn-admin" style="padding: 5px 12px; font-size: 0.8rem;">Activate</a>'
            else:
                action_btn = '<span style="color: #22c55e;"><i class="fa fa-check-circle"></i> Active</span>'
            
            user_list.append({
                'Name': ur.name,
                'Login ID': ur.loginid,
                'Email': ur.email,
                'Mobile': ur.mobile,
                'City': ur.city,
                'Status': ur.status.capitalize(),
                'Action': action_btn
            })
        
        df = pd.DataFrame(user_list)
        df_html = df.to_html(classes='premium-table', index=False, escape=False)
        return render(request, 'admins/RegisteredUsers.html', {'data': mark_safe(df_html)})
    else:
        return render(request, 'admins/RegisteredUsers.html', {'data': None})


def AdminActivaUsers(request):
    if request.method == 'GET':
        uid = request.GET.get('uid')
        status = 'activated'
        UserRegistrationModel.objects.filter(id=uid).update(status=status)
        messages.success(request, 'User account has been activated successfully.')
        return ViewRegisteredUsers(request)


def AdminHome(request):
    return render(request, 'admins/AdminHome.html')