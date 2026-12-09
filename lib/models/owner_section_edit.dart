import '../widgets/responsive_shell.dart';
import 'package:flutter/material.dart';
import '../theme.dart';

class OwnerSectionEdit {
  final Map<String,dynamic> initialData;
  final Future<void> Function(Map<String,dynamic> updates) onSave;
  const OwnerSectionEdit({required this.initialData,required this.onSave});
}

mixin OwnerSectionEditState<T extends StatefulWidget> on State<T> {
  OwnerSectionEdit? get sectionEdit;
  bool get draftEnabled => sectionEdit == null;
  bool savingSection = false;
  Future<void> saveSection(Map<String,dynamic> updates) async {
    if(savingSection || sectionEdit == null)return;
    setState(()=>savingSection=true);
    try {
      await sectionEdit!.onSave(updates);
      if(mounted)Navigator.pop(context,true);
    }catch(error){
      if(!mounted)return;
      setState(()=>savingSection=false);
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content:Text('Could not save changes: $error')));
    }
  }
}

class OwnerSaveChangesBar extends StatelessWidget {
  final VoidCallback onSave;
  final bool saving;
  const OwnerSaveChangesBar({super.key,required this.onSave,this.saving=false});
  @override Widget build(BuildContext context)=>Container(
    decoration:const BoxDecoration(color:Color(0xFF023336),border:Border(top:BorderSide(color:Color(0xFF52787A)))),
    child:SafeArea(top:false,child:Padding(padding:const EdgeInsets.fromLTRB(18,12,18,12),child:Center(heightFactor:1,child:SizedBox(height:54,width:ResponsiveShell.isWebPreview(context)?520:double.infinity,
      child:ElevatedButton.icon(onPressed:saving?null:onSave,
        style:ElevatedButton.styleFrom(backgroundColor:AppTheme.teal,foregroundColor:Colors.white,shape:RoundedRectangleBorder(borderRadius:BorderRadius.circular(18))),
        icon:saving?const SizedBox(width:18,height:18,child:CircularProgressIndicator(strokeWidth:2,color:Colors.white)):const Icon(Icons.cloud_done_outlined),
        label:Text(saving?'Saving…':'Save changes',style:const TextStyle(fontWeight:FontWeight.w700)),
      ))))),
  );
}

Map<String,dynamic> ownerRegistrationArguments(Map<String,dynamic> hostel,Map<String,dynamic> user){
  final p=Map<String,dynamic>.from(hostel['mess_info'] as Map? ?? {});
  List<String> list(dynamic value)=>value is List?value.map((e)=>e.toString()).toList():[];
  return {
    'ownerEmail':user['email']?.toString()??'', 'ownerName':user['name']?.toString()??'Owner',
    'hostelName':hostel['name']?.toString()??'', 'hostelType':hostel['hostel_type']?.toString()??'girls',
    'city':hostel['city']?.toString()??'', 'area':hostel['area']?.toString()??'', 'address':hostel['address']?.toString()??'',
    'latitude':double.tryParse(hostel['latitude']?.toString()??'')??33.6844,
    'longitude':double.tryParse(hostel['longitude']?.toString()??'')??73.0479,
    'totalFloors':int.tryParse(hostel['floors']?.toString()??'')??1,
    'totalRooms':int.tryParse(hostel['total_rooms']?.toString()??'')??0,
    'totalCapacity':int.tryParse(hostel['total_capacity']?.toString()??'')??0,
    'roomTypes':hostel['room_types_available'] is List?hostel['room_types_available']:[],
    'facilities':{...list(hostel['facilities']),...list(hostel['amenities'])}.toList(),
    'messIncluded':p['mess_included']==true,'extraMessCharges':p['extra_mess_charges']==true,
    'messCharges':p['mess_charges']?.toString()??'', 'mealsPerDay':int.tryParse(p['meals_per_day']?.toString()??'')??3,
    'mealType':p['meal_type']?.toString()??'Both','mealTimings':list(p['meal_timings']),'menuItems':list(p['menu_items']),
    'attendanceSystem':p['attendance_system']==true,'entryCardSystem':p['entry_card_system']==true,
    'cctvInstalled':p['cctv_installed']==true,'cctvAreas':list(p['cctv_areas']),'wardenOnsite':p['warden_onsite']==true,
    'guardShifts':list(p['guard_shifts']),'hasCurfew':p['has_curfew']==true,'curfewTime':p['curfew_time']?.toString()??'',
    'attendanceType':p['attendance_type']?.toString()??list(p['attendance_methods']).join(', '),
    'lateEntryAllowed':p['late_entry_allowed']==true,'parentAbsenceNotification':p['parent_absence_notification']==true,
    'guestPolicy':p['guest_policy']?.toString()??'Not Allowed','paymentMethods':list(p['payment_methods']),
    'finePolicy':p['fine_policy']==true,'fineDetails':p['fine_details']?.toString()??'','additionalRules':list(hostel['rules']),
  };
}

String hostelProfileSummary(String value){
  final metadata=RegExp(r'^(Mess Included|Extra Mess Charges|Mess Charges|Meals Per Day|Meal Type|Meal Timings|Menu Items|Attendance System|Entry Card System|CCTV Installed|CCTV Areas|Warden Onsite|Guard Shifts|Curfew|Curfew Time|Attendance Type|Late Entry Allowed|Guardian Absence Notification|Guest Policy|Payment Methods|Fine Policy|Fine Details|Additional Rules|Additional Facilities|Additional Rules Notes):');
  return value.split('\n').where((line)=>!metadata.hasMatch(line.trim())).map((line)=>line.startsWith('Profile Summary: ')?line.substring(17):line).join('\n').trim();
}
