importScripts('https://www.gstatic.com/firebasejs/10.12.5/firebase-app-compat.js');
importScripts('https://www.gstatic.com/firebasejs/10.12.5/firebase-messaging-compat.js');

firebase.initializeApp({
  apiKey: 'AIzaSyBhAQ7j42oW0vLojSztC4osxzQ_UXts_1U',
  appId: '1:620915948190:web:0cc342d754d65ab738598f',
  messagingSenderId: '620915948190',
  projectId: 'staybuddy-c936b',
  authDomain: 'staybuddy-c936b.firebaseapp.com',
  storageBucket: 'staybuddy-c936b.firebasestorage.app',
  measurementId: 'G-Z6LVM57LHW',
});

// FCM displays the notification payload while this web app is in the background.
firebase.messaging();
