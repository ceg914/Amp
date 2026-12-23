/* SONATLAS.exe: 함께 설치한 Python(runtime\python.exe)으로 SONATLAS를 켜는 작은 실행 파일.
 *
 *   SONATLAS.exe [파일·폴더] [--lite|--full]   프로그램 실행 (콘솔 창 없음)
 *   SONATLAS.exe --addons [옵션]               추가 기능 설치 창 (scripts\addons.py, 콘솔 창)
 *   SONATLAS.exe --shortcut-id <바로가기.lnk>  바로가기에 작업 표시줄 ID를 적음 (설치 프로그램이 씀)
 *
 * PyInstaller로 얼리지 않는 이유: 분석은 sys.executable -m amp.engine.worker 로 따로 돌고, PyTorch 등은 나중에
 * pip로 더 설치한다. 둘 다 진짜 python.exe가 있어야 한다.
 *
 * 사용자 이름이 한글이어도 되게 W API만 쓴다. PC에 있는 다른 Python 설정(PYTHONHOME·PYTHONPATH·사용자 패키지)은
 * 지우고 넘긴다. 분석 프로세스도 이 환경을 물려받는다.
 */
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define COBJMACROS
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <propsys.h>
#include <propvarutil.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#define APP_ID L"SONATLAS.SONATLAS" /* amp/app/main.py의 APP_USER_MODEL_ID와 같아야 한다 */
#define PATH_CHARS 32768

static const PROPERTYKEY KEY_APP_ID = {
    {0x9F4C2855, 0x9F79, 0x4B39, {0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3}}, 5};

static void fail(const wchar_t *text) {
    MessageBoxW(NULL, text, L"SONATLAS", MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
}

/* GetCommandLineW에서 실행 파일 이름 다음부터. 따옴표를 다시 만들지 않으려고 원문을 그대로 넘긴다. */
static const wchar_t *skip_token(const wchar_t *p) {
    BOOL quoted = FALSE;
    while (*p && (quoted || (*p != L' ' && *p != L'\t'))) {
        if (*p == L'"') quoted = !quoted;
        p++;
    }
    while (*p == L' ' || *p == L'\t') p++;
    return p;
}

static int set_shortcut_id(const wchar_t *lnk) {
    IShellLinkW *link = NULL;
    IPersistFile *file = NULL;
    IPropertyStore *store = NULL;
    PROPVARIANT v;
    HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    if (FAILED(hr)) return 2;
    hr = CoCreateInstance(&CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER, &IID_IShellLinkW, (void **)&link);
    if (SUCCEEDED(hr)) hr = IShellLinkW_QueryInterface(link, &IID_IPersistFile, (void **)&file);
    if (SUCCEEDED(hr)) hr = IPersistFile_Load(file, lnk, STGM_READWRITE);
    if (SUCCEEDED(hr)) hr = IShellLinkW_QueryInterface(link, &IID_IPropertyStore, (void **)&store);
    if (SUCCEEDED(hr)) {
        PropVariantInit(&v);
        v.vt = VT_LPWSTR;
        v.pwszVal = (LPWSTR)APP_ID;
        hr = IPropertyStore_SetValue(store, &KEY_APP_ID, &v);
        if (SUCCEEDED(hr)) hr = IPropertyStore_Commit(store);
        if (SUCCEEDED(hr)) hr = IPersistFile_Save(file, lnk, TRUE);
    }
    if (store) IPropertyStore_Release(store);
    if (file) IPersistFile_Release(file);
    if (link) IShellLinkW_Release(link);
    CoUninitialize();
    return SUCCEEDED(hr) ? 0 : 2;
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmd, int show) {
    static wchar_t dir[PATH_CHARS], python[PATH_CHARS], log_path[PATH_CHARS], msg[PATH_CHARS + 512];
    const wchar_t *args = skip_token(GetCommandLineW());
    wchar_t *line;
    size_t size;
    BOOL addons = FALSE;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    HANDLE log = INVALID_HANDLE_VALUE, nul = INVALID_HANDLE_VALUE;
    SECURITY_ATTRIBUTES sa = {sizeof(sa), NULL, TRUE};
    DWORD n, code = 1, flags;
    (void)inst; (void)prev; (void)cmd; (void)show;

    if (wcsncmp(args, L"--shortcut-id", 13) == 0 && (args[13] == L' ' || args[13] == L'\t')) {
        int argc = 0;
        wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        return argv && argc == 3 ? set_shortcut_id(argv[2]) : 2;
    }

    n = GetModuleFileNameW(NULL, dir, PATH_CHARS);
    if (n == 0 || n >= PATH_CHARS || !wcsrchr(dir, L'\\')) {
        fail(L"설치 폴더를 찾지 못했습니다.");
        return 1;
    }
    *wcsrchr(dir, L'\\') = 0;
    _snwprintf(python, PATH_CHARS - 1, L"%ls\\runtime\\python.exe", dir);
    if (GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES) {
        _snwprintf(msg, PATH_CHARS + 511, L"실행에 필요한 파일이 없습니다.\n%ls\n\nSONATLAS Setup을 다시 실행해 설치해 주세요. "
                   L"SONATLAS.exe만 다른 곳으로 옮기면 실행되지 않습니다. 바탕 화면에는 바로가기를 만드세요.", python);
        fail(msg);
        return 1;
    }

    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONSTARTUP", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    SetEnvironmentVariableW(L"PYTHONFAULTHANDLER", L"1"); /* DLL 안에서 충돌해도 어디였는지 기록 파일에 남긴다 */

    if (wcsncmp(args, L"--addons", 8) == 0 && (args[8] == 0 || args[8] == L' ' || args[8] == L'\t')) {
        addons = TRUE;
        args = skip_token(args);
    }

    size = wcslen(python) + wcslen(dir) + wcslen(args) + 64;
    line = (wchar_t *)malloc(size * sizeof(wchar_t));
    if (!line) return 1;
    /* -P: 지금 폴더를 모듈 찾는 곳에 넣지 않는다. amp는 runtime의 sonatlas.pth가 알려 준다. */
    if (addons)
        _snwprintf(line, size, L"\"%ls\" -P \"%ls\\app\\scripts\\addons.py\" %ls", python, dir, args);
    else
        _snwprintf(line, size, L"\"%ls\" -P -m amp %ls", python, args);
    line[size - 1] = 0;

    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    flags = addons ? CREATE_NEW_CONSOLE : CREATE_NO_WINDOW;
    if (addons) {
        si.lpTitle = L"SONATLAS 추가 기능 설치";
    } else {
        /* 창이 뜨기 전에 난 오류도 볼 수 있게 출력을 파일로 받는다 (켤 때마다 새로 씀) */
        n = GetTempPathW(PATH_CHARS - 32, log_path);
        if (n > 0 && n < PATH_CHARS - 32) {
            wcscat(log_path, L"SONATLAS-launch.log");
            log = CreateFileW(log_path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, NULL);
        }
        nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
        if (nul != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdInput = nul;
            si.hStdOutput = si.hStdError = log != INVALID_HANDLE_VALUE ? log : nul;
        }
    }
    if (!CreateProcessW(python, line, NULL, NULL, (si.dwFlags & STARTF_USESTDHANDLES) != 0, flags, NULL, NULL, &si, &pi)) {
        _snwprintf(msg, PATH_CHARS + 511, L"SONATLAS를 시작하지 못했습니다 (Windows 오류 %lu).\n%ls", GetLastError(), python);
        fail(msg);
        return 1;
    }
    AllowSetForegroundWindow(pi.dwProcessId);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
    if (code != 0 && !addons && GetEnvironmentVariableW(L"SONATLAS_NO_DIALOG", NULL, 0) == 0) {
        _snwprintf(msg, PATH_CHARS + 511, L"SONATLAS가 오류로 끝났습니다 (코드 %lu).\n\n자세한 내용:\n%ls", code,
                   log != INVALID_HANDLE_VALUE ? log_path : L"(기록 파일을 만들지 못했습니다)");
        fail(msg);
    }
    return (int)code;
}
