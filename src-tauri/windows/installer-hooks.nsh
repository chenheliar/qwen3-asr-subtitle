; NSIS installer hooks for 视频字幕生成器.
;
; Recognition models live under <install dir>\models\... and are downloaded by
; the app, not bundled in the installer. Installing or upgrading must never
; delete, move or overwrite existing model files. This hook only:
;   1. refuses to silently create a second copy when switching install scope;
;   2. creates the models directory when it is missing;
;   3. grants normal users write access ONLY to the models directory
;      (recursively), so the app can download models without elevation.
;
; Do not add Delete / File instructions for the models directory here.
!macro NSIS_HOOK_PREINSTALL
  ; Switching between "just me" (HKCU) and "all users" (HKLM) creates a new
  ; installation record instead of upgrading the old one. Ask the user to
  ; uninstall the old copy first so models are not left in an old directory.
  ${If} $MultiUser.InstallMode == "AllUsers"
    ReadRegStr $0 HKCU "${UNINSTKEY}" "UninstallString"
    ReadRegStr $1 HKLM "${UNINSTKEY}" "UninstallString"
    ${If} $0 != ""
    ${AndIf} $1 == ""
      MessageBox MB_ICONSTOP "检测到当前用户已安装这个应用。$\r$\n$\r$\n如果要升级现有程序，请关闭安装器后重新运行，并在安装范围页选择“仅为我安装”，安装器会沿用原目录并保留模型。$\r$\n$\r$\n如果要改为“为所有用户安装”，请先卸载旧版；卸载不会删除 models 中的模型文件。"
      Abort
    ${EndIf}
  ${Else}
    ReadRegStr $0 HKLM "${UNINSTKEY}" "UninstallString"
    ReadRegStr $1 HKCU "${UNINSTKEY}" "UninstallString"
    ${If} $0 != ""
    ${AndIf} $1 == ""
      MessageBox MB_ICONSTOP "检测到已有“为所有用户安装”的程序。$\r$\n$\r$\n如果要升级现有程序，请关闭安装器后重新运行，并在安装范围页选择“为所有用户安装”，安装器会沿用原目录并保留模型。$\r$\n$\r$\n如果要改为“仅为我安装”，请先卸载旧版；卸载不会删除 models 中的模型文件。"
      Abort
    ${EndIf}
  ${EndIf}

  ; Create only the directory. Existing models inside it are left untouched.
  ClearErrors
  CreateDirectory "$INSTDIR\models"
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "无法创建模型目录：$INSTDIR\models$\r$\n$\r$\n请检查目录权限，或改选其他安装文件夹后重试。"
    Abort
  ${EndIf}

  ; Only models becomes writable by normal users; program binaries stay protected.
  ; S-1-5-11 is NT AUTHORITY\Authenticated Users, independent of Windows language.
  nsExec::ExecToLog 'icacls "$INSTDIR\models" /grant *S-1-5-11:(OI)(CI)M /T /Q'
  Pop $2
  ${If} $2 != 0
    MessageBox MB_ICONSTOP "无法为模型目录设置写入权限：$INSTDIR\models$\r$\n$\r$\n请检查目录权限，或改选其他安装文件夹后重试。"
    Abort
  ${EndIf}
!macroend
