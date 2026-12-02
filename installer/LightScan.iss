#ifndef AppDir
  #define AppDir "..\dist\LightScan"
#endif
#ifndef ReleaseDir
  #define ReleaseDir "..\dist"
#endif

[Setup]
AppId={{7120217D-E838-4E36-AB1F-C5C2555392D0}
AppName=LightScan
AppVersion=1.5.2
AppPublisher=LightScan
AppPublisherURL=https://github.com/Yindfeng/LightScan
DefaultDirName={localappdata}\Programs\LightScan
DisableDirPage=no
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
SetupIconFile=..\assets\LightScan.ico
UninstallDisplayIcon={app}\LightScan.exe
OutputDir={#ReleaseDir}
OutputBaseFilename=LightScan-1.5.2-Windows-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=yes
RestartApplications=no
VersionInfoVersion=1.5.2.0

[Languages]
Name: "zhcn"; MessagesFile: "ChineseSimplified.isl"

[Messages]
SelectDirLabel3=LightScan 将在此文件夹中安装。安装后，可从开始菜单打开 LightScan。
ButtonNext=下一步(&N)

[Files]
Source: "{#AppDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式"; Flags: unchecked

[Icons]
Name: "{userdesktop}\LightScan"; Filename: "{app}\LightScan.exe"; WorkingDir: "{app}"; Tasks: desktopicon
Name: "{userprograms}\LightScan"; Filename: "{app}\LightScan.exe"; WorkingDir: "{app}"

[InstallDelete]
Type: files; Name: "{userdesktop}\轻扫 LightScan.lnk"
Type: files; Name: "{userprograms}\轻扫 LightScan.lnk"

[Run]
Filename: "{app}\LightScan.exe"; Description: "打开 LightScan"; Flags: nowait postinstall skipifsilent
