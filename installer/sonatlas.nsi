; SONATLAS Setup.exe (NSIS 3). installer/build_windows.py가 -D로 값을 넘겨 만든다.
; 관리자 권한 없이 사용자 폴더에 설치한다. 추가 기능(PyTorch 등)을 나중에 pip로 더 설치하므로 쓰기 가능한 폴더여야 한다.
;
; 조용히 설치:  SONATLAS-Setup.exe /S [/ADDONS=separation,lyrics] [/D=C:\폴더]
; 지우는 것은 설치 폴더 안의 app·lib·runtime·licenses와 이 프로그램이 만든 파일뿐이다. 프로젝트·설정·모델은 건드리지 않는다.

Unicode true
!ifdef FAST
  SetCompressor zlib
!else
  SetCompressor /SOLID lzma
  SetCompressorDictSize 64
!endif

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "WinVer.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"
!include "Sections.nsh"

; 앱 설정(QSettings)은 HKCU\Software\SONATLAS에 있으므로 설치 정보는 다른 키에 둔다
!define REG_SETUP "Software\SONATLAS-Setup"
!define REG_UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\SONATLAS"
!define MARK "install.ini"
!define MAX_DIR 100 ; PyTorch 파일 경로(최대 126자)를 붙여도 Windows 한도 260자를 넘지 않게

Name "SONATLAS"
Caption "SONATLAS ${VERSION} 설치"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\SONATLAS"
InstallDirRegKey HKCU "${REG_SETUP}" "InstallDir"
RequestExecutionLevel user
ManifestDPIAware true
BrandingText "SONATLAS ${VERSION}"
ShowInstDetails nevershow
ShowUninstDetails nevershow

VIProductVersion "${VERSION4}"
VIAddVersionKey /LANG=1042 "ProductName" "SONATLAS"
VIAddVersionKey /LANG=1042 "FileDescription" "SONATLAS Setup"
VIAddVersionKey /LANG=1042 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1042 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=1042 "LegalCopyright" ""

Var Addons

!define MUI_ICON "${ICON}"
!define MUI_UNICON "${ICON}"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${SIDEBAR}"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "${SIDEBAR}"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "SONATLAS ${VERSION} 설치"
!define MUI_WELCOMEPAGE_TEXT "보컬 분리·자동 채보·피아노 롤 편집기 SONATLAS를 설치합니다.$\r$\n$\r$\nPython을 따로 설치하지 않아도 됩니다. 관리자 권한도 필요 없습니다.$\r$\n$\r$\n이미 설치돼 있으면 프로그램만 새 판으로 바꿉니다. 프로젝트, 설정, 내려받은 모델과 추가 기능은 그대로 둡니다.$\r$\n$\r$\n설치하기 전에 SONATLAS를 닫아 주세요."
!insertmacro MUI_PAGE_WELCOME
!define MUI_COMPONENTSPAGE_SMALLDESC
!insertmacro MUI_PAGE_COMPONENTS
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckDir
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\SONATLAS.exe"
!define MUI_FINISHPAGE_RUN_TEXT "SONATLAS 실행"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Korean"

!macro CHECK_RUNNING un
Function ${un}CheckRunning
  ${Do}
    ${IfNot} ${FileExists} "$INSTDIR\runtime\python.exe"
      Return
    ${EndIf}
    ClearErrors
    FileOpen $0 "$INSTDIR\runtime\python.exe" a ; 실행 중인 exe는 쓰기로 열리지 않는다 (내용은 바꾸지 않음)
    ${IfNot} ${Errors}
      FileClose $0
      Return
    ${EndIf}
    ${If} ${Cmd} `MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "SONATLAS가 켜져 있습니다. 작업을 저장하고 닫은 뒤 [다시 시도]를 누르세요." /SD IDCANCEL IDCANCEL`
      SetErrorLevel 3
      Abort "SONATLAS가 켜져 있어 멈췄습니다."
    ${EndIf}
  ${Loop}
FunctionEnd
!macroend
!insertmacro CHECK_RUNNING ""
!insertmacro CHECK_RUNNING "un."

; 다른 파일이 든 폴더에 섞어 설치하지 않는다 (제거할 때 사용자 파일을 지우지 않게)
Function CheckDir
  StrLen $0 "$INSTDIR"
  StrCpy $1 "$INSTDIR" 1 -1
  ${If} $1 == "\"
  ${AndIf} $0 > 3 ; "C:\"는 그대로
    StrCpy $INSTDIR "$INSTDIR" -1
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\${MARK}"
    Return
  ${EndIf}
  ${GetFileName} "$INSTDIR" $0
  ${If} $0 != "SONATLAS"
    StrCpy $1 "$INSTDIR" 1 -1
    ${If} $1 == "\"
      StrCpy $1 "SONATLAS"
      StrCpy $INSTDIR "$INSTDIR$1"
    ${Else}
      StrCpy $INSTDIR "$INSTDIR\SONATLAS"
    ${EndIf}
    ${If} ${FileExists} "$INSTDIR\${MARK}"
      Return
    ${EndIf}
  ${EndIf}
  StrLen $0 "$INSTDIR"
  ${If} $0 > ${MAX_DIR}
    MessageBox MB_OK|MB_ICONEXCLAMATION "폴더 경로가 너무 깁니다($0자). ${MAX_DIR}자 이하인 곳을 골라 주세요.$\r$\n$INSTDIR" /SD IDOK
    SetErrorLevel 4
    Abort
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\*.*"
    ${DirState} "$INSTDIR" $0
    ${If} $0 = 1
      MessageBox MB_OK|MB_ICONEXCLAMATION "이 폴더에 다른 파일이 있습니다. 빈 폴더나 새 폴더를 골라 주세요.$\r$\n$INSTDIR" /SD IDOK
      SetErrorLevel 4
      Abort
    ${EndIf}
  ${EndIf}
  ClearErrors
  CreateDirectory "$INSTDIR"
  FileOpen $0 "$INSTDIR\${MARK}.tmp" w
  ${If} ${Errors}
    MessageBox MB_OK|MB_ICONEXCLAMATION "이 폴더에 파일을 쓸 수 없습니다. 다른 폴더를 골라 주세요.$\r$\n$INSTDIR" /SD IDOK
    SetErrorLevel 4
    Abort
  ${EndIf}
  FileClose $0
  Delete "$INSTDIR\${MARK}.tmp"
FunctionEnd

Section "SONATLAS (필수)" SecMain
  SectionIn RO
  ${If} ${Silent}
    Call CheckDir
  ${EndIf}
  Call CheckRunning
  SetShellVarContext current
  ${If} ${FileExists} "$INSTDIR\${MARK}"
    DetailPrint "이전 판의 프로그램 파일을 지웁니다"
    RMDir /r "$INSTDIR\app"
    RMDir /r "$INSTDIR\lib"
    RMDir /r "$INSTDIR\licenses"
    ReadINIStr $0 "$INSTDIR\${MARK}" "SONATLAS" "Python"
    ${If} $0 != "${PYMINOR}" ; Python 판이 다르면 추가 기능도 다시 설치해야 한다
      RMDir /r "$INSTDIR\runtime"
    ${EndIf}
  ${EndIf}
  SetOutPath "$INSTDIR"
  WriteINIStr "$INSTDIR\${MARK}" "SONATLAS" "Version" "${VERSION}"
  WriteINIStr "$INSTDIR\${MARK}" "SONATLAS" "Python" "${PYMINOR}"
  SetOverwrite on
  ClearErrors
  File /r "${STAGE}/*"
  ${If} ${Errors}
    SetErrorLevel 5
    MessageBox MB_OK|MB_ICONSTOP "파일을 모두 쓰지 못했습니다. 디스크 공간을 확인하고 SONATLAS를 닫은 뒤 다시 설치해 주세요." /SD IDOK
    Abort
  ${EndIf}
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\SONATLAS"
  CreateShortcut "$SMPROGRAMS\SONATLAS\SONATLAS.lnk" "$INSTDIR\SONATLAS.exe"
  ExecWait '"$INSTDIR\SONATLAS.exe" --shortcut-id "$SMPROGRAMS\SONATLAS\SONATLAS.lnk"'
  CreateShortcut "$SMPROGRAMS\SONATLAS\SONATLAS 추가 기능 설치.lnk" "$INSTDIR\SONATLAS.exe" "--addons"
  CreateShortcut "$SMPROGRAMS\SONATLAS\SONATLAS 제거.lnk" "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "${REG_SETUP}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${REG_UNINST}" "DisplayName" "SONATLAS"
  WriteRegStr HKCU "${REG_UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${REG_UNINST}" "DisplayIcon" "$INSTDIR\SONATLAS.exe"
  WriteRegStr HKCU "${REG_UNINST}" "Publisher" "SONATLAS"
  WriteRegStr HKCU "${REG_UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${REG_UNINST}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${REG_UNINST}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${REG_UNINST}" "EstimatedSize" ${SIZE_KB}
  WriteRegDWORD HKCU "${REG_UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${REG_UNINST}" "NoRepair" 1
SectionEnd

Section "바탕 화면 바로가기" SecDesktop
  SetOutPath "$INSTDIR"
  CreateShortcut "$DESKTOP\SONATLAS.lnk" "$INSTDIR\SONATLAS.exe"
  ExecWait '"$INSTDIR\SONATLAS.exe" --shortcut-id "$DESKTOP\SONATLAS.lnk"'
SectionEnd

!macro ADDON key
  ${If} $Addons == ""
    StrCpy $Addons "${key}"
  ${Else}
    StrCpy $Addons "$Addons,${key}"
  ${EndIf}
!macroend

SectionGroup /e "추가 기능 (인터넷에서 받음)" SecAddons
  Section "보컬 분리" SecSeparation
    !insertmacro ADDON "separation"
  SectionEnd
  Section "가사 인식" SecLyrics
    !insertmacro ADDON "lyrics"
  SectionEnd
  Section /o "외부 피치 모델 (실험)" SecPitch
    !insertmacro ADDON "pitch"
  SectionEnd
  Section /o "일본어 한자 읽기" SecJapanese
    !insertmacro ADDON "pron_japanese"
  SectionEnd
SectionGroupEnd

Section "-addons"
  ${If} ${Silent}
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/ADDONS=" $Addons
    ${If} ${Errors}
      StrCpy $Addons ""
    ${EndIf}
  ${EndIf}
  ${If} $Addons != ""
    DetailPrint "추가 기능을 설치합니다 (새로 열린 검은 창에서 진행)"
    ${If} ${Silent}
      ExecWait '"$INSTDIR\SONATLAS.exe" --addons --install $Addons --no-pause' $0
    ${Else}
      ExecWait '"$INSTDIR\SONATLAS.exe" --addons --install $Addons' $0
    ${EndIf}
    ${If} $0 != 0
      SetErrorLevel 6
      MessageBox MB_OK|MB_ICONEXCLAMATION "추가 기능 설치를 마치지 못했습니다. SONATLAS는 설치됐습니다.$\r$\n시작 메뉴의 'SONATLAS 추가 기능 설치'에서 다시 시도할 수 있습니다." /SD IDOK
    ${EndIf}
  ${EndIf}
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecMain} "프로그램과 실행에 필요한 Python·라이브러리. 인터넷 없이 설치됩니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "바탕 화면에 SONATLAS 바로가기를 만듭니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecAddons} "지금 설치하지 않아도 시작 메뉴의 'SONATLAS 추가 기능 설치'에서 나중에 고를 수 있습니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecSeparation} "PyTorch·Demucs. NVIDIA GPU에 맞는 판을 골라 약 0.6~2.6GB를 받습니다. 노래에서 보컬을 나눌 때 필요합니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecLyrics} "OpenAI Whisper와 영어 발음 사전. PyTorch가 없으면 함께 설치합니다. 인식 모델은 처음 쓸 때 받습니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecPitch} "CREPE·FCPE 가중치 약 110MB. PyTorch가 없으면 함께 설치합니다."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecJapanese} "일본어 가사의 한자를 읽는 사전. 설치 약 250MB."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "64비트 Windows가 필요합니다." /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
  ${IfNot} ${AtLeastWin10}
    MessageBox MB_OK|MB_ICONSTOP "Windows 10 이상이 필요합니다." /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
  StrCpy $Addons ""
  ; 다시 설치할 때 이미 있는 추가 기능은 기본으로 끈다 (켜면 다시 설치)
  ${If} ${FileExists} "$INSTDIR\runtime\Lib\site-packages\torch\*.*"
  ${AndIf} ${FileExists} "$INSTDIR\runtime\Lib\site-packages\demucs\*.*"
    !insertmacro UnselectSection ${SecSeparation}
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\runtime\Lib\site-packages\whisper\*.*"
    !insertmacro UnselectSection ${SecLyrics}
  ${EndIf}
FunctionEnd

Section "Uninstall"
  SetShellVarContext current
  ${IfNot} ${FileExists} "$INSTDIR\${MARK}"
    MessageBox MB_OK|MB_ICONSTOP "SONATLAS 설치 폴더가 아니어서 멈췄습니다.$\r$\n$INSTDIR" /SD IDOK
    SetErrorLevel 4
    Abort
  ${EndIf}
  Call un.CheckRunning
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\lib"
  RMDir /r "$INSTDIR\licenses"
  RMDir /r "$INSTDIR\runtime"
  Delete "$INSTDIR\SONATLAS.exe"
  Delete "$INSTDIR\${MARK}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR" ; 비었을 때만 지워진다 (사용자가 넣은 파일은 남긴다)
  Delete "$SMPROGRAMS\SONATLAS\SONATLAS.lnk"
  Delete "$SMPROGRAMS\SONATLAS\SONATLAS 추가 기능 설치.lnk"
  Delete "$SMPROGRAMS\SONATLAS\SONATLAS 제거.lnk"
  RMDir "$SMPROGRAMS\SONATLAS"
  Delete "$DESKTOP\SONATLAS.lnk"
  DeleteRegKey HKCU "${REG_UNINST}"
  DeleteRegKey HKCU "${REG_SETUP}"
  DetailPrint "프로젝트, 설정, 내려받은 모델은 지우지 않았습니다."
SectionEnd
